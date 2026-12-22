# Local Jenkins controller with the tools the Jenkinsfile calls: Python 3.13, the Docker
# CLI, kubectl and kustomize. For one local run, not for production.
# Steps: docs/MLOPS_WORKFLOW.md, section 7.
#
#   docker build -f mlops/jenkins/Dockerfile -t voyage-jenkins:local mlops/jenkins
FROM jenkins/jenkins:lts-jdk21

USER root
ARG PYTHON_FULL=3.13.5
ARG KUBECTL_VERSION=v1.34.1
ARG KUSTOMIZE_VERSION=v5.7.1

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
RUN UV_PYTHON_INSTALL_DIR=/opt/python uv python install ${PYTHON_FULL}
ENV PATH=/opt/python/cpython-${PYTHON_FULL}-linux-x86_64-gnu/bin:$PATH

COPY --from=docker:cli /usr/local/bin/docker /usr/local/bin/docker
COPY --from=docker:cli /usr/local/libexec/docker/cli-plugins/docker-buildx /usr/local/libexec/docker/cli-plugins/docker-buildx

RUN curl -fsSL -o /usr/local/bin/kubectl https://dl.k8s.io/release/${KUBECTL_VERSION}/bin/linux/amd64/kubectl \
    && chmod +x /usr/local/bin/kubectl \
    && curl -fsSL https://github.com/kubernetes-sigs/kustomize/releases/download/kustomize%2F${KUSTOMIZE_VERSION}/kustomize_${KUSTOMIZE_VERSION}_linux_amd64.tar.gz \
       | tar -xz -C /usr/local/bin kustomize

RUN jenkins-plugin-cli --plugins git workflow-aggregator credentials-binding timestamper junit ws-cleanup
