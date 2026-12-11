# Docker twin of containers/carla.def for hosts without Apptainer (AWS Deep Learning AMI).
# Same base image, interpreter and packages, so episodes match the Slurm-built carla.sif.
#   docker build -t w3d-carla:0.9.15 -f containers/carla.Dockerfile containers
FROM carlasim/carla:0.9.15
USER root
RUN export DEBIAN_FRONTEND=noninteractive \
 && apt-get update && apt-get install -y --no-install-recommends python3.8 python3-pip libjpeg-turbo8 libtiff5 \
 && rm -rf /var/lib/apt/lists/*
# bionic's pip is too old to see 0.9.15's manylinux wheels; upgrade it first, then fall back to
# the wheel shipped inside the image if PyPI still has nothing for this interpreter.
RUN python3.8 -m pip install --no-cache-dir --upgrade pip setuptools wheel \
 && (python3.8 -m pip install --no-cache-dir "carla==0.9.15" \
     || python3.8 -m pip install --no-cache-dir /home/carla/PythonAPI/carla/dist/carla-0.9.15-cp38-*.whl) \
 && python3.8 -m pip install --no-cache-dir "numpy<2" pyyaml networkx shapely av imageio scipy
ENV CARLA_ROOT=/home/carla PYTHONPATH=/home/carla/PythonAPI/carla W3D_IN_CONTAINER=1
