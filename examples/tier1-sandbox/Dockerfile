# Pinned by digest, not by the floating `node:24` tag. A tag is a pointer the
# registry can move; a digest is the image. Dependabot (see
# .github/dependabot.yml) raises PRs to move the digest forward — but only
# within this tag, so moving to the next Node LTS is a manual edit. Node 24 is
# the current LTS; the official devcontainer's node:20 reached end-of-life on
# 2026-04-30 and no longer receives security fixes.
FROM node:26@sha256:f8e5d4bb28fa55c74f1345166a082a10b7c68f22304350c1ce0d18358ae94996

ARG TZ
ENV TZ="$TZ"

# Pinned like everything else in this image: `latest` would make two builds of
# the same Dockerfile install different agents. Bump deliberately.
ARG CLAUDE_CODE_VERSION=2.1.332

# Install basic development tools and iptables/ipset
RUN apt-get update && apt-get install -y --no-install-recommends \
  less \
  git \
  procps \
  sudo \
  fzf \
  zsh \
  man-db \
  unzip \
  gnupg2 \
  gh \
  iptables \
  ipset \
  iproute2 \
  dnsutils \
  aggregate \
  jq \
  nano \
  vim \
  python3 \
  python3-venv \
  && apt-get clean && rm -rf /var/lib/apt/lists/*

# Ensure default node user has access to /usr/local/share
RUN mkdir -p /usr/local/share/npm-global && \
  chown -R node:node /usr/local/share

ARG USERNAME=node

# Persist bash history.
RUN SNIPPET="export PROMPT_COMMAND='history -a' && export HISTFILE=/commandhistory/.bash_history" \
  && mkdir /commandhistory \
  && touch /commandhistory/.bash_history \
  && chown -R $USERNAME /commandhistory

# Set `DEVCONTAINER` environment variable to help with orientation
ENV DEVCONTAINER=true

# Create workspace and config directories and set permissions
RUN mkdir -p /workspace /home/node/.claude && \
  chown -R node:node /workspace /home/node/.claude

WORKDIR /workspace

# git-delta, verified before it is installed. A downloaded .deb is executed
# with root privileges by dpkg, so "whatever that URL served today" is not an
# acceptable input: a compromised release asset, or anyone able to intercept
# the fetch, would own the image. Checksums are per-architecture and must be
# updated together with GIT_DELTA_VERSION — that coupling is the point.
ARG GIT_DELTA_VERSION=0.18.2
ARG GIT_DELTA_SHA256_amd64=1658c7b61825d411b50734f34016101309e4b6e7f5799944cf8e4ac542cebd7f
ARG GIT_DELTA_SHA256_arm64=937781aa7788e1510858743fff6c9a8b4a69fe0a22a7c8a69493e633227939a9
RUN set -eux; \
  ARCH="$(dpkg --print-architecture)"; \
  case "$ARCH" in \
    amd64) SHA="$GIT_DELTA_SHA256_amd64" ;; \
    arm64) SHA="$GIT_DELTA_SHA256_arm64" ;; \
    *) echo "No pinned git-delta checksum for architecture $ARCH" >&2; exit 1 ;; \
  esac; \
  DEB="git-delta_${GIT_DELTA_VERSION}_${ARCH}.deb"; \
  wget "https://github.com/dandavison/delta/releases/download/${GIT_DELTA_VERSION}/${DEB}"; \
  echo "${SHA}  ${DEB}" | sha256sum -c -; \
  dpkg -i "$DEB"; \
  rm "$DEB"

# No uv / Python MCP runtime in here, deliberately: the only MCP server this
# sandbox talks to runs on the host. Installing one in-container would add
# weight and attack surface for a server that must never run here anyway.

# Set up non-root user
USER node

# Install global packages
ENV NPM_CONFIG_PREFIX=/usr/local/share/npm-global
ENV PATH=$PATH:/usr/local/share/npm-global/bin

# Set the default shell to zsh rather than sh
ENV SHELL=/bin/zsh

# Set the default editor and visual
ENV EDITOR=nano
ENV VISUAL=nano

# Default powerline10k theme. The script is downloaded, checked, and only then
# run — `wget | sh` hands whatever that URL returns full control of the build,
# with no opportunity to notice it changed. Update the checksum alongside the
# version.
ARG ZSH_IN_DOCKER_VERSION=1.2.0
ARG ZSH_IN_DOCKER_SHA256=f74e5b08c295b6c3886654bb63c688e5ea16c58a4209435c4ddbab2c42fe9b41
RUN set -eux; \
  wget -O /tmp/zsh-in-docker.sh \
    "https://github.com/deluan/zsh-in-docker/releases/download/v${ZSH_IN_DOCKER_VERSION}/zsh-in-docker.sh"; \
  echo "${ZSH_IN_DOCKER_SHA256}  /tmp/zsh-in-docker.sh" | sha256sum -c -; \
  sh /tmp/zsh-in-docker.sh \
    -p git \
    -p fzf \
    -a "source /usr/share/doc/fzf/examples/key-bindings.zsh" \
    -a "source /usr/share/doc/fzf/examples/completion.zsh" \
    -a "export PROMPT_COMMAND='history -a' && export HISTFILE=/commandhistory/.bash_history" \
    -x; \
  rm /tmp/zsh-in-docker.sh

# Install Claude
RUN npm install -g @anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}

# Copy and set up firewall script + entrypoint.
# The devcontainer runs the firewall from `postStartCommand`; Compose has no
# such hook, so we run it from the entrypoint on every container start instead.
COPY init-firewall.sh /usr/local/bin/
USER root
RUN chmod +x /usr/local/bin/init-firewall.sh && \
  echo "node ALL=(root) NOPASSWD: /usr/local/bin/init-firewall.sh" > /etc/sudoers.d/node-firewall && \
  chmod 0440 /etc/sudoers.d/node-firewall && \
  printf '%s\n' \
    '#!/bin/bash' \
    'set -e' \
    '# Apply the default-deny egress firewall before handing control over.' \
    'sudo /usr/local/bin/init-firewall.sh' \
    'exec "$@"' \
    > /usr/local/bin/sandbox-entrypoint.sh && \
  chmod +x /usr/local/bin/sandbox-entrypoint.sh
USER node

ENTRYPOINT ["/usr/local/bin/sandbox-entrypoint.sh"]
CMD ["zsh"]
