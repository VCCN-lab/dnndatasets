#!/bin/bash

# Generate Docker and/or Singularity container definition files using neurodocker

set -e

# neurodocker is run from PyPI with uvx, so generating the definitions
# needs neither Docker nor a neurodocker image. The version is pinned
# because it decides what the generated files look like.
NEURODOCKER="uvx neurodocker@2.0.2"

# uv is pinned to one release, so the image records the version it
# carries.
UV_TARBALL="https://github.com/astral-sh/uv/releases/download/0.10.9/uv-x86_64-unknown-linux-gnu.tar.gz"

# Singularity sources %environment when the image runs, so every build
# step exports these itself. They place the environment at /opt/venv
# and the interpreter at /opt/uv-python.
UV_ENV="export UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_PYTHON=3.11 UV_LINK_MODE=copy"

# The trailing "$@" carries the arguments of
# `apptainer run IMAGE dnndatasets download ...` to the command line.
# Docker appends arguments to an exec-form ENTRYPOINT itself.
SINGULARITY_ENTRYPOINT='/home/dnndatasets/dnndatasets-entrypoint.sh  dnndatasets "$@"'

# The image receives the files named here and nothing else. .git is
# among them because setuptools-scm reads the package version from it
# when uv installs the project. Docker and Singularity get the same list.
COPY_FILES=(README.md LICENSE dnndatasets-entrypoint.sh /home/dnndatasets/)
COPY_PACKAGE=(dnndatasets /home/dnndatasets/dnndatasets)
COPY_GIT=(.git /home/dnndatasets/.git)

# Singularity's %files has no ignore file, so the package directory
# arrives with whatever a local run left in it: the download cache and
# byte-compiled files. Both paths are inside the image.
DROP_HOST_CACHES="rm -rf /home/dnndatasets/dnndatasets/cache \
&& find /home/dnndatasets/dnndatasets -name __pycache__ -prune \
-exec rm -rf {} +"

# Place uv where every user of the image can read it, and keep the
# environment and the interpreter out of root's home so that Apptainer,
# which runs as the invoking user, can read them too.
UV_INSTALL="$UV_ENV && curl -fsSL $UV_TARBALL | tar -xz -C /usr/local/bin --strip-components=1 uv-x86_64-unknown-linux-gnu/uv uv-x86_64-unknown-linux-gnu/uvx && chmod a+rx /usr/local/bin/uv /usr/local/bin/uvx && uv python install --no-cache 3.11 && chmod -R a+rX /opt/uv-python"

# av reads video container metadata for stimulus set comparison, and
# datalad backs version_control=True.
UV_EXTRAS="--extra video --extra version-control"

# Dependencies first, from pyproject.toml and uv.lock alone: a change to
# the sources then reuses this layer, torch included.
UV_SYNC_DEPS="$UV_ENV && cd /home/dnndatasets && uv sync --locked --no-cache --no-install-project $UV_EXTRAS && chmod -R a+rX /opt/venv"

# Then the project itself, which installs one package. Each chmod sits
# in the step that creates the path it covers, and uv writes files that
# other users can read.
UV_SYNC_PROJECT="$UV_ENV && $DROP_HOST_CACHES && cd /home/dnndatasets && uv sync --locked --no-cache $UV_EXTRAS"

# Generate Dockerfile using neurodocker
generate_docker() {
  $NEURODOCKER generate docker \
             --base-image debian:bookworm-slim \
             --pkg-manager apt \
             --install git num-utils curl nano zip git-annex \
             --env UV_PROJECT_ENVIRONMENT=/opt/venv \
                   UV_PYTHON_INSTALL_DIR=/opt/uv-python \
                   UV_PYTHON=3.11 \
                   UV_LINK_MODE=copy \
                   PATH='/opt/venv/bin:$PATH' \
             --run-bash "$UV_INSTALL" \
             --copy ./pyproject.toml /home/dnndatasets/pyproject.toml \
             --copy ./uv.lock /home/dnndatasets/uv.lock \
             --run-bash "$UV_SYNC_DEPS" \
             --copy "${COPY_FILES[@]}" \
             --copy "${COPY_PACKAGE[@]}" \
             --copy "${COPY_GIT[@]}" \
             --run-bash "$UV_SYNC_PROJECT" \
             --run-bash "chmod +x /home/dnndatasets/dnndatasets-entrypoint.sh" \
             --env IS_DOCKER=1 \
             --workdir '/tmp/' \
             --entrypoint "/home/dnndatasets/dnndatasets-entrypoint.sh  dnndatasets"
    }

# Generate Singularity definition file using neurodocker
generate_singularity() {
  $NEURODOCKER generate singularity \
             --base-image debian:bookworm-slim \
             --pkg-manager apt \
             --install git num-utils curl nano zip git-annex \
             --env UV_PROJECT_ENVIRONMENT=/opt/venv \
                   UV_PYTHON_INSTALL_DIR=/opt/uv-python \
                   UV_PYTHON=3.11 \
                   UV_LINK_MODE=copy \
                   PATH='/opt/venv/bin:$PATH' \
             --run-bash "$UV_INSTALL" \
             --copy ./pyproject.toml /home/dnndatasets/pyproject.toml \
             --copy ./uv.lock /home/dnndatasets/uv.lock \
             --run-bash "$UV_SYNC_DEPS" \
             --copy "${COPY_FILES[@]}" \
             --copy "${COPY_PACKAGE[@]}" \
             --copy "${COPY_GIT[@]}" \
             --run-bash "$UV_SYNC_PROJECT" \
             --run-bash "chmod +x /home/dnndatasets/dnndatasets-entrypoint.sh" \
             --env IS_SINGULARITY=1 \
             --workdir '/tmp/' \
             --entrypoint "$SINGULARITY_ENTRYPOINT"
}

# Build Docker image from generated Dockerfile
build_docker() {
    echo "  → Building Docker image..."
    echo "    This may take several minutes..."
    docker build -t dnndatasets:local .
    echo "  → Docker image build completed"
    echo "    Run with: docker run -p 8888:8888 dnndatasets:local"
}

# Build Apptainer/Singularity image from generated definition file
build_singularity() {
    echo "  → Building Apptainer/Singularity image..."
    echo "    --fakeroot needs subuid and subgid ranges for your user."
    echo "    Set APPTAINER_TMPDIR to a local directory you own."
    if command -v apptainer > /dev/null; then
        apptainer build --fakeroot dnndatasets.sif Singularity.def
    else
        singularity build --fakeroot dnndatasets.sif Singularity.def
    fi
    echo "  → Image build completed"
    echo "    Run with: apptainer run dnndatasets.sif"
}

# Display usage instructions
show_usage() {
    echo "Usage: $0 [docker|singularity|both] [local]"
    echo ""
    echo "DESCRIPTION:"
    echo "  Generate container definition files using neurodocker."
    echo ""
    echo "ARGUMENTS:"
    echo "  docker       Generate Dockerfile only"
    echo "  singularity  Generate Singularity definition file only"  
    echo "  both         Generate both Docker and Singularity files (default)"
    echo "  local        Also build the image(s) locally"
    echo ""
    echo "EXAMPLES:"
    echo "  $0                    # Generate both definition files"
    echo "  $0 docker            # Generate Dockerfile only"
    echo "  $0 singularity       # Generate Singularity.def only"
    echo "  $0 both local        # Generate both files and build images"
    echo "  $0 docker local      # Generate and build Docker image"
    echo ""
    echo "REQUIREMENTS:"
    echo "  - uv (runs neurodocker from PyPI; generating needs nothing else)"
    echo "  - Docker (only for building the Docker image)"
    echo "  - Apptainer or Singularity (only for building that image)"
    echo ""
    echo "OUTPUT FILES:"
    echo "  - Dockerfile: Docker container definition"
    echo "  - Singularity.def: Singularity container definition"  
    echo "  - dnndatasets:local: Docker image (if built)"
    echo "  - dnndatasets.sif: Singularity image (if built)"
}

echo "=== dnndatasets Container Generation ==="
echo ""

# Initialize control flags
GENERATE_DOCKER=false
GENERATE_SINGULARITY=false
BUILD_LOCAL=false

echo "Parsing arguments..."

# Default: generate both if no arguments
if [ $# -eq 0 ]; then
    echo "  → No arguments, generating both definition files"
    GENERATE_DOCKER=true
    GENERATE_SINGULARITY=true
fi

# Parse command line arguments
for arg in "$@"; do
    echo "  → Processing: $arg"
    case $arg in
        docker)
            echo "    ✓ Will generate Dockerfile"
            GENERATE_DOCKER=true
            ;;
        singularity)
            echo "    ✓ Will generate Singularity definition"
            GENERATE_SINGULARITY=true
            ;;
        both)
            echo "    ✓ Will generate both definitions"
            GENERATE_DOCKER=true
            GENERATE_SINGULARITY=true
            ;;
        local)
            echo "    ✓ Will build images locally"
            BUILD_LOCAL=true
            ;;
        help|--help|-h)
            show_usage
            exit 0
            ;;
        *)
            echo "    ✗ Error: Unknown argument '$arg'"
            echo ""
            show_usage
            exit 1
            ;;
    esac
done

echo ""
echo "Configuration:"
echo "  - Generate Dockerfile: $GENERATE_DOCKER"
echo "  - Generate Singularity.def: $GENERATE_SINGULARITY" 
echo "  - Build locally: $BUILD_LOCAL"
echo ""

# Ensure at least one generation option is selected
if [ "$GENERATE_DOCKER" = false ] && [ "$GENERATE_SINGULARITY" = false ]; then
    echo "Error: No generation options selected."
    echo ""
    show_usage
    exit 1
fi

echo "=== GENERATION PHASE ==="
echo ""

if [ "$GENERATE_DOCKER" = true ]; then
    echo "Generating Dockerfile..."
    generate_docker > Dockerfile
    echo "✓ Dockerfile saved ($(wc -l < Dockerfile) lines)"
    echo ""
fi

if [ "$GENERATE_SINGULARITY" = true ]; then
    echo "Generating Singularity definition..."
    generate_singularity > Singularity.def
    echo "✓ Singularity.def saved ($(wc -l < Singularity.def) lines)"
    echo ""
fi

if [ "$BUILD_LOCAL" = true ]; then
    echo "=== BUILD PHASE ==="
    echo ""
    
    if [ "$GENERATE_DOCKER" = true ]; then
        build_docker
        echo ""
    fi
    
    if [ "$GENERATE_SINGULARITY" = true ]; then
        build_singularity
        echo ""
    fi
else
    echo "=== COMPLETE ==="
    echo ""
    echo "✓ Definition files generated"
    echo ""
    echo "To build images:"
    if [ "$GENERATE_DOCKER" = true ]; then
        echo "  docker build -t dnndatasets:local ."
    fi
    if [ "$GENERATE_SINGULARITY" = true ]; then
        echo "  apptainer build --fakeroot dnndatasets.sif Singularity.def"
    fi
    echo ""
fi

echo "=== SUMMARY ==="
echo ""
if [ "$GENERATE_DOCKER" = true ]; then
    echo "✓ Dockerfile"
fi
if [ "$GENERATE_SINGULARITY" = true ]; then
    echo "✓ Singularity.def"
fi
if [ "$BUILD_LOCAL" = true ]; then
    if [ "$GENERATE_DOCKER" = true ]; then
        echo "✓ Docker image: dnndatasets:local"
    fi
    if [ "$GENERATE_SINGULARITY" = true ] && [ -f "dnndatasets.sif" ]; then
        echo "✓ Singularity image: dnndatasets.sif"
    fi
fi
echo ""