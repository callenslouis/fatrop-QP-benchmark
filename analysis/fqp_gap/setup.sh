#!/bin/bash
# Recreate the tools the scripts in this directory expect inside the container (all under
# /tmp; nothing is installed into the container's system prefix):
#   /tmp/perf_host/p           host perf, bundled with its own libraries (the image has no perf)
#   /tmp/fatrop_dbg/build_V/   private libfatrop builds, selected with LD_LIBRARY_PATH:
#       build              installed source and flags, + -g (same machine code)
#       build_symb         + -Wl,-Bsymbolic-functions
#       build_native       + -march=native
#       build_symb_native  both
#       build_qp           + patches/fatrop_qp_lean_fused.patch
#   /tmp/fqp_gap/perf/         perf recordings
#
# Run on the HOST from the repo root:  bash analysis/fqp_gap/setup.sh [variant ...]
# (default: all variants). Container: $CONTAINER, else the running fatrop-qp-benchmark one.
set -e
C=${CONTAINER:-$(docker ps --format '{{.Names}}' | grep -E 'fatrop-qp-benchmark-fatrop-run|qp_benchmark_container' | head -1)}
[ -n "$C" ] || { echo "no running benchmark container found (set CONTAINER)"; exit 1; }
VARIANTS=${*:-build build_symb build_native build_symb_native build_qp}
echo "container: $C, variants: $VARIANTS"

# 1. perf: host binary + its shared libraries + loader, run through a wrapper
PERF=/usr/lib/linux-tools/$(uname -r)/perf
[ -x "$PERF" ] || { echo "no $PERF on the host (install linux-tools-$(uname -r))"; exit 1; }
B=$(mktemp -d)/perf_host
mkdir -p $B/lib
cp $PERF $B/perf
for l in $(ldd $PERF | awk '/=>/{print $3} /ld-linux/{print $1}'); do cp -L $l $B/lib/; done
printf '#!/bin/sh\nexec /tmp/perf_host/lib/ld-linux-x86-64.so.2 --library-path /tmp/perf_host/lib /tmp/perf_host/perf "$@"\n' > $B/p
chmod +x $B/p
docker exec $C rm -rf /tmp/perf_host
docker cp $B $C:/tmp/perf_host
rm -rf $(dirname $B)
docker exec $C /tmp/perf_host/p --version

# 2. private Fatrop builds from the installed source (/solvers/fatrop)
docker exec $C bash -c "
set -e
mkdir -p /tmp/fatrop_dbg /tmp/fqp_gap/perf
cd /tmp/fatrop_dbg
if [ ! -d src ]; then cp -r /solvers/fatrop src; rm -rf src/build; fi
if [ ! -d src_qp ]; then
  cp -r src src_qp
  git -C src_qp apply /fatrop-QP-benchmark/patches/fatrop_qp_lean_fused.patch
fi
for v in $VARIANTS; do
  case \$v in
    build)             S=src;    CXX='-g';               LD='' ;;
    build_symb)        S=src;    CXX='-g';               LD='-Wl,-Bsymbolic-functions' ;;
    build_native)      S=src;    CXX='-g -march=native'; LD='' ;;
    build_symb_native) S=src;    CXX='-g -march=native'; LD='-Wl,-Bsymbolic-functions' ;;
    build_qp)          S=src_qp; CXX='-g';               LD='' ;;
    *) echo \"unknown variant \$v\"; exit 1 ;;
  esac
  rm -rf \$v; mkdir \$v; cd \$v
  cmake ../\$S -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=\"\$CXX\" \
    -DCMAKE_SHARED_LINKER_FLAGS=\"\$LD\" -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF > cmake.log
  nice make -j8 fatrop > make.log
  echo \"built /tmp/fatrop_dbg/\$v/src/libfatrop.so\"
  cd ..
done
"
