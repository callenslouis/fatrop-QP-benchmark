"""
Kinematics and meshes of the robots behind the atlas and quadruped_arm problems
(data/robots, see fetch_robot_models.py), for the robot views of
animate_solutions.py. numpy only.

UrdfModel: URDF joints, link meshes (decimated, data/robots/<robot>_meshes.npz,
links without a mesh fall back to their collision boxes / cylinders) and link
masses; forward kinematics, world triangles of all meshes, center of mass.

AtlasRobot / ArmGo1Robot map a state of the problem's QP (deviation coordinates,
as in DAOCP's data) to a robot configuration, following ReLUQP.jl's models
(examples/atlas/atlas_utils.jl, examples/quadruped_with_arm/quadruped_utils.jl),
which built the linearized dynamics with RigidBodyDynamics.jl:
  - atlas: x = x_ref + dx, x = [q (29 joint angles); v (29)], the joints in
    RigidBodyDynamics' order of ReLUQP's mechanism (its torque-limit table,
    checked against DAOCP's d_u); no floating base: the left foot is pinned to
    the ground (fixed joint world -> l_foot)
  - quadruped_arm: dx = [rotation error (3, axis-angle, x = x_ref * exp(dx));
    base position (3); joint angles (20); velocities (26)], the 20 joints in
    RigidBodyDynamics' configuration order, i.e. breadth first through the URDF
    (checked against the cost weights of DAOCP's data); the four feet are
    pinned (the dynamics' foot constraints), the 12 inputs after the 20 joint
    torques are the foot contact forces (world frame) relative to lam_ref
"""

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / 'data'
ROBOTS = DATA / 'robots'


def rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_angle_matrix(axis, angle):
    axis = np.asarray(axis, dtype=float)
    n = np.linalg.norm(axis)
    if n < 1e-15 or angle == 0:
        return np.eye(3)
    a = axis / n
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def quat_matrix(q):
    """Rotation matrix of a unit quaternion [w, x, y, z] (RigidBodyDynamics' order)."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def transform(R=None, p=None):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if p is not None:
        T[:3, 3] = p
    return T


def origin_of(el):
    """4x4 transform of a URDF <origin> (identity if absent)."""
    o = el.find('origin') if el is not None else None
    if o is None:
        return np.eye(4)
    xyz = [float(v) for v in o.get('xyz', '0 0 0').split()]
    rpy = [float(v) for v in o.get('rpy', '0 0 0').split()]
    return transform(rpy_matrix(*rpy), xyz)


def box_mesh(size):
    sx, sy, sz = np.asarray(size) / 2
    V = np.array([[x, y, z] for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)])
    F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return V, F


def cylinder_mesh(radius, length, n=12):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([radius * np.cos(a), radius * np.sin(a)], axis=1)
    V = np.concatenate([np.c_[ring, np.full(n, -length / 2)], np.c_[ring, np.full(n, length / 2)],
                        [[0, 0, -length / 2], [0, 0, length / 2]]])
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [[i, j, n + j], [i, n + j, n + i], [2 * n, j, i], [2 * n + 1, n + i, n + j]]
    return V, np.array(F)


@dataclass
class Joint:
    name: str
    type: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray

    @property
    def movable(self):
        return self.type in ('revolute', 'continuous', 'prismatic')

    def local(self, q):
        """Transform parent link -> child link at joint position q."""
        if self.type in ('revolute', 'continuous'):
            return self.origin @ transform(axis_angle_matrix(self.axis, q))
        if self.type == 'prismatic':
            return self.origin @ transform(p=self.axis * q)
        return self.origin


@dataclass
class Link:
    name: str
    meshes: list = field(default_factory=list)  # [(V (n, 3) in the link frame, F (m, 3))]
    mass: float = 0.0
    com: np.ndarray = field(default_factory=lambda: np.zeros(3))


class UrdfModel:
    def __init__(self, urdf_path, meshes_npz=None, min_primitive=0.02):
        root = ET.parse(urdf_path).getroot()
        meshes = dict(np.load(meshes_npz)) if meshes_npz is not None and Path(meshes_npz).exists() else {}
        self.joints = {}
        self.children = {}  # link -> joints with this parent link, in URDF order
        for j in root.findall('joint'):
            axis_el = j.find('axis')
            axis = np.array([float(v) for v in axis_el.get('xyz').split()]) if axis_el is not None \
                else np.array([1.0, 0, 0])
            joint = Joint(j.get('name'), j.get('type'), j.find('parent').get('link'), j.find('child').get('link'),
                          origin_of(j), axis)
            self.joints[joint.name] = joint
            self.children.setdefault(joint.parent, []).append(joint)
        self.parent_joint = {j.child: j for j in self.joints.values()}
        self.links = {}
        for l in root.findall('link'):
            link = Link(l.get('name'))
            for v in l.findall('visual'):
                link.meshes += self._geometry(v, meshes, min_primitive)
            if not link.meshes:  # e.g. a mesh not converted (Go1 trunk): its collision geometry
                for c in l.findall('collision'):
                    link.meshes += self._geometry(c, meshes, min_primitive, mesh_allowed=False)
            inertial = l.find('inertial')
            if inertial is not None and inertial.find('mass') is not None:
                link.mass = float(inertial.find('mass').get('value'))
                link.com = origin_of(inertial)[:3, 3]
            self.links[link.name] = link
        roots = [n for n in self.links if n not in self.parent_joint]
        assert len(roots) == 1, f"URDF with {len(roots)} root links"
        self.root = roots[0]
        self.order = self._topological_links()
        self._pack_meshes()

    @staticmethod
    def _geometry(el, meshes, min_primitive, mesh_allowed=True):
        T = origin_of(el)
        g = el.find('geometry')[0]
        if g.tag == 'mesh':
            key = g.get('filename').removeprefix('package://')
            if not mesh_allowed or f'{key}|V' not in meshes:
                return []
            scale = np.array([float(s) for s in g.get('scale', '1 1 1').split()])
            V, F = meshes[f'{key}|V'].astype(float) * scale, meshes[f'{key}|F']
        elif g.tag == 'box':
            size = [float(s) for s in g.get('size').split()]
            if max(size) < min_primitive:
                return []
            V, F = box_mesh(size)
        elif g.tag == 'cylinder':
            r, length = float(g.get('radius')), float(g.get('length'))
            if max(2 * r, length) < min_primitive:
                return []
            V, F = cylinder_mesh(r, length)
        else:  # spheres: contact points (atlas feet) or tiny feet markers, not drawn
            return []
        return [(V @ T[:3, :3].T + T[:3, 3], np.asarray(F))]

    def _topological_links(self):
        order, frontier = [], [self.root]
        while frontier:
            link = frontier.pop(0)
            order.append(link)
            frontier += [j.child for j in self.children.get(link, [])]
        return order

    def breadth_first_joints(self):
        """Movable joints breadth first from the root, children in URDF order: the
        configuration order of RigidBodyDynamics.jl's parse_urdf."""
        out, frontier = [], [self.root]
        while frontier:
            link = frontier.pop(0)
            for j in self.children.get(link, []):
                if j.movable:
                    out.append(j.name)
                frontier.append(j.child)
        return out

    def _pack_meshes(self):
        V, F, vlink, flink = [], [], [], []
        index = {name: i for i, name in enumerate(self.order)}
        n = 0
        for name in self.order:
            for Vl, Fl in self.links[name].meshes:
                V.append(Vl)
                F.append(Fl + n)
                vlink.append(np.full(len(Vl), index[name]))
                flink.append(np.full(len(Fl), index[name]))
                n += len(Vl)
        self.V_local = np.concatenate(V) if V else np.zeros((0, 3))
        self.F = np.concatenate(F) if F else np.zeros((0, 3), dtype=int)
        self.vertex_link = np.concatenate(vlink) if vlink else np.zeros(0, dtype=int)
        self.face_link = np.concatenate(flink) if flink else np.zeros(0, dtype=int)
        self.link_index = index

    # ------------------------------------------------------------------
    def fk(self, q, T_root=None):
        """World transforms {link: 4x4} for joint positions q {joint name: value}
        (missing joints at 0) and the root link pose T_root."""
        T = {self.root: np.eye(4) if T_root is None else T_root}
        for link in self.order[1:]:
            j = self.parent_joint[link]
            T[link] = T[j.parent] @ j.local(q.get(j.name, 0.0))
        return T

    def stacked(self, T):
        """(n_links, 4, 4) transforms in self.order."""
        return np.stack([T[name] for name in self.order])

    def triangles(self, T):
        """World triangles (n_faces, 3, 3) of all link meshes."""
        Ts = self.stacked(T)
        R, p = Ts[self.vertex_link, :3, :3], Ts[self.vertex_link, :3, 3]
        Vw = np.einsum('nij,nj->ni', R, self.V_local) + p
        return Vw[self.F]

    def com(self, T):
        m = np.array([self.links[n].mass for n in self.order])
        c = np.array([T[n][:3, :3] @ self.links[n].com + T[n][:3, 3] for n in self.order])
        return (m[:, None] * c).sum(axis=0) / m.sum()

    def skeleton(self, T, links=None):
        """Segments parent joint origin -> child link origin, for a stick figure."""
        segs = []
        for link in self.order[1:]:
            if links is not None and link not in links:
                continue
            j = self.parent_joint[link]
            a, b = T[j.parent][:3, 3], T[link][:3, 3]
            if np.linalg.norm(b - a) > 1e-6:
                segs.append([a, b])
        return segs

    def actuating_joint(self, link):
        """The movable joint that moves link relative to its parent (None for fixed links:
        walks up fixed joints to the nearest movable one)."""
        while link in self.parent_joint:
            j = self.parent_joint[link]
            if j.movable:
                return j.name
            link = j.parent
        return None


def support_polygon(points_xy):
    """Convex hull (counter-clockwise) of 2D points (monotone chain)."""
    pts = sorted(map(tuple, np.round(np.asarray(points_xy), 12)))
    if len(pts) < 3:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


# ----------------------------------------------------------------------
# problem-specific mappings
# ----------------------------------------------------------------------
class AtlasRobot:
    """Atlas standing on its pinned left foot (ReLUQP.jl atlas_utils.jl)."""
    # RigidBodyDynamics' joint order of ReLUQP's mechanism (re-rooted at the pinned
    # foot): the order of its torque-limit table, = DAOCP's atlas.npz d_u
    JOINTS = ['l_leg_akx', 'l_leg_aky', 'l_leg_kny', 'l_leg_hpy', 'l_leg_hpx', 'l_leg_hpz', 'back_bkz',
              'r_leg_hpz', 'back_bky', 'r_leg_hpx', 'back_bkx', 'r_leg_hpy', 'l_arm_shz', 'r_arm_shz',
              'r_leg_kny', 'l_arm_shx', 'r_arm_shx', 'r_leg_aky', 'l_arm_ely', 'r_arm_ely', 'r_leg_akx',
              'l_arm_elx', 'r_arm_elx', 'l_arm_uwy', 'r_arm_uwy', 'l_arm_mwx', 'r_arm_mwx', 'l_arm_lwy',
              'r_arm_lwy']
    LIMITS = {'leg_akx': 360., 'leg_aky': 740., 'leg_kny': 890., 'leg_hpy': 840., 'leg_hpx': 530.,
              'leg_hpz': 275., 'back_bkz': 106., 'back_bky': 445., 'back_bkx': 300., 'arm_shz': 87.,
              'arm_shx': 99., 'arm_ely': 63., 'arm_elx': 112., 'arm_uwy': 25., 'arm_mwx': 25., 'arm_lwy': 25.}
    STANCE_FOOT = 'l_foot'
    END_EFFECTORS = ('head', 'r_foot')
    # contact spheres of the foot sole in the URDF (radius 0.01)
    SOLE = np.array([[-0.0876, 0.066], [-0.0876, -0.0626], [0.1728, 0.066], [0.1728, -0.0626]])
    SOLE_Z = -0.07645 - 0.01

    def __init__(self):
        self.model = UrdfModel(ROBOTS / 'atlas.urdf', ROBOTS / 'atlas_meshes.npz')
        data = np.load(DATA / 'atlas.npz')
        self.x_ref, self.u_ref, self.limits = data['x_ref'], data['u_ref'], data['d_u']
        assert np.allclose(self.limits, [self.LIMITS[j.split('_', 1)[1] if j[0] in 'lr' else j]
                                         for j in self.JOINTS]), "unexpected Atlas joint order"
        self.nq = len(self.JOINTS)
        self.joint_limit = dict(zip(self.JOINTS, self.limits))
        # ReLUQP: the foot frame is fixed in the world, unrotated, so that the pelvis is
        # above the origin in the zero configuration and the foot frame 0.08 above z = 0
        T0 = self.model.fk({})
        pelvis_in_foot = np.linalg.inv(T0[self.STANCE_FOOT]) @ T0[self.model.root]
        self.T_world_foot = transform(p=[-pelvis_in_foot[0, 3], -pelvis_in_foot[1, 3], 0.08])
        self.ground_z = 0.08 + self.SOLE_Z
        self.support = (self.SOLE + self.T_world_foot[:2, 3])

    def config(self, dx):
        q = self.x_ref[:self.nq] + np.asarray(dx)[:self.nq]
        return dict(zip(self.JOINTS, q))

    def pose(self, dx):
        """World link transforms of the plant state dx (deviation from x_ref)."""
        q = self.config(dx)
        T = self.model.fk(q)
        T_root = self.T_world_foot @ np.linalg.inv(T[self.STANCE_FOOT])
        return {k: T_root @ v for k, v in T.items()}

    def torques(self, du):
        """{joint: applied torque}, u = u_ref + du."""
        return dict(zip(self.JOINTS, self.u_ref + np.asarray(du)[:self.nq]))

    def contact_forces(self, T, du):
        return []


class ArmGo1Robot:
    """Unitree Go1 with a WidowX 250s arm, feet pinned (ReLUQP.jl quadruped_utils.jl)."""
    # input order of ReLUQP's model: leg torques, arm torques, then the contact forces
    LEG_JOINTS = ['FR_hip_joint', 'FL_hip_joint', 'RR_hip_joint', 'RL_hip_joint', 'FR_thigh_joint',
                  'FL_thigh_joint', 'RR_thigh_joint', 'RL_thigh_joint', 'FR_calf_joint', 'FL_calf_joint',
                  'RR_calf_joint', 'RL_calf_joint']
    ARM_JOINTS = ['widow_waist', 'widow_shoulder', 'widow_elbow', 'widow_forearm_roll', 'widow_wrist_angle',
                  'widow_wrist_rotate', 'widow_left_finger', 'widow_right_finger']
    TORQUE_LIMITS = [23.7] * 12 + [10, 20, 15, 2, 5, 1, 5, 5]
    FEET = ['FR_foot', 'FL_foot', 'RR_foot', 'RL_foot']
    END_EFFECTORS = ('wx250s/ee_gripper_link',)

    def __init__(self):
        self.model = UrdfModel(ROBOTS / 'widowGo1.urdf', ROBOTS / 'widowGo1_meshes.npz')
        ref = np.load(ROBOTS / 'widowGo1_ref.npz')
        self.x_ref, self.u_ref, self.lam_ref = ref['x_ref'], ref['u_ref'], ref['lam_ref']
        self.JOINTS = self.model.breadth_first_joints()
        # the cost weights of DAOCP's data put the arm joints at these configuration indices
        arm_idx = [i for i, j in enumerate(self.JOINTS) if j.startswith('widow')]
        assert arm_idx == [0, 5, 10, 15, 16, 17, 18, 19] and len(self.JOINTS) == 20, \
            f"unexpected quadruped joint order: {self.JOINTS}"
        self.input_joints = self.LEG_JOINTS + self.ARM_JOINTS
        self.joint_limit = dict(zip(self.input_joints, self.TORQUE_LIMITS))
        self.R_ref = quat_matrix(self.x_ref[:4])
        T = self.pose(np.zeros(52))
        self.ground_z = float(np.mean([T[f][2, 3] for f in self.FEET])) - 0.02  # foot sphere radius 0.02

    def config(self, dx):
        dx = np.asarray(dx)
        return dict(zip(self.JOINTS, self.x_ref[7:27] + dx[6:26]))

    def pose(self, dx):
        dx = np.asarray(dx)
        rot = dx[0:3]
        R = self.R_ref @ axis_angle_matrix(rot, np.linalg.norm(rot))
        T_base = transform(R, self.x_ref[4:7] + dx[3:6])
        return self.model.fk(self.config(dx), T_base)

    def torques(self, du):
        return dict(zip(self.input_joints, self.u_ref + np.asarray(du)[:20]))

    def contact_forces(self, T, du):
        """[(foot position, force (world))] for u = [torques; lam - lam_ref]."""
        lam = self.lam_ref + np.asarray(du)[20:32]
        return [(T[f][:3, 3], lam[3 * i:3 * i + 3]) for i, f in enumerate(self.FEET)]

    @property
    def support(self):
        T = self.pose(np.zeros(52))
        return support_polygon([T[f][:2, 3] for f in self.FEET])


ROBOT_OF = {'atlas': AtlasRobot, 'quadruped_arm': ArmGo1Robot}
