#!/bin/bash

echo "Building Docker image..."

# Build the image from the Dockerfile in the current directory
# docker build --no-cache -t fatrop_qp_image .
docker build -t fatrop_qp_image .

# clear
echo "Starting docker container..."

# Start docker container
xhost +local:docker

docker run -it \
    -v .:/fatrop-QP-benchmark \
    --name fatrop_qp_container \
    --env="DISPLAY=$DISPLAY" \
    --env="QT_X11_NO_MITSHM=1" \
    --net=host \
    --privileged \
    fatrop_qp_image \
    bash
