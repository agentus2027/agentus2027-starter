# syntax=docker/dockerfile:1
# AgentUS 2027 submission image: TEMPLATE (public baseline, CPU only, no weights).
# Build from the repository root (BuildKit reads baseline/docker/Dockerfile.dockerignore):
#   docker buildx build --load --build-context data=data/train \
#     -f baseline/docker/Dockerfile -t agentus-starter:dev .
# Run like the organisers do (no network, read-only, non-root uid 10001; /output must be writable by it):
#   mkdir -p runs/docker && chmod a+rwx runs/docker
#   docker run --rm --network none --read-only --tmpfs /tmp:rw,exec,size=8g --user 10001:10001 \
#     -v "$PWD/data/val_inputs:/input:ro" -v "$PWD/runs/docker:/output" agentus-starter:dev run
#
# For your own image: start from a CUDA base if you need the GPU, pin every package, copy your
# weights into the image (nothing may be downloaded at run time) and declare their licences in
# WEIGHTS_LICENSES.yaml.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    XDG_CACHE_HOME=/tmp/.cache \
    HF_HOME=/tmp/.cache/hf \
    TORCH_HOME=/tmp/.cache/torch \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    AGENT_TASKS=/opt/agent/tasks.json \
    PYTHONPATH=/opt/agent

COPY baseline/docker/requirements.txt /opt/agent/requirements.txt
RUN pip install --no-cache-dir -r /opt/agent/requirements.txt

COPY baseline/ /opt/agent/baseline/
# training / inference code of the task tools (tools/README.md); used only when AGENT_MODELS is set (or with --models)
COPY tools/ /opt/agent/tools/
# To ship trained tools (needs PyTorch; for the GPU start from a CUDA base image), uncomment, add
# `--build-context models=runs/tools` to the build command, and set AGENT_MODELS:
# RUN pip install --no-cache-dir -r /opt/agent/tools/requirements.txt
# COPY --from=models . /opt/agent/models/
# ENV AGENT_MODELS=/opt/agent/models
# public task catalogue, taken from your downloaded train package
COPY --from=data tasks.json /opt/agent/tasks.json
COPY baseline/docker/WEIGHTS_LICENSES.yaml /opt/agent/WEIGHTS_LICENSES.yaml
COPY baseline/docker/agent /usr/local/bin/agent

RUN chmod -R a+rX /opt/agent && chmod a+rx /usr/local/bin/agent && \
    useradd --uid 10001 --create-home --home-dir /home/agent agent
USER 10001

ENTRYPOINT ["agent"]
CMD ["run"]
