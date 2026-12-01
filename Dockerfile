FROM ubuntu:22.04

ARG USER_ID
ARG GROUP_ID
ARG USER_NAME

# Pinned so the image is reproducible.  PYTHON_VERSION must track .python-version.
ARG PYTHON_VERSION=3.13.14
# .runtime/baselines/hermes-agent/.python-version pins 3.11, and uv honours it when it
# builds that checkout's venv.  Without a 3.11 in the image uv tries to download
# one at run time into the root-owned UV_PYTHON_INSTALL_DIR and dies with EACCES.
# Two interpreters in one image is not two images: both live under /usr, /usr/bin/python3
# stays 3.13, and hermes's requires-through-3.13 range means either would work --
# 3.11 is installed only so the checkout's own pin resolves offline.
ARG HERMES_PYTHON_VERSION=3.11
ARG UV_VERSION=0.12.2
ARG HIMALAYA_VERSION=v1.2.0
# Node must satisfy the strictest consumer: .runtime/baselines/openclaw's package.json asks
# for ">=22.22.3 <23 || >=24.15.0 <25 || >=25.9.0".  claude-code and codex both
# accept anything modern, so one 24.x LTS covers all three CLIs.
ARG NODE_VERSION=v24.19.0
# Vendor Onboarding's Claude baseline invokes Anthropic's official CLI.
ARG CLAUDE_CODE_VERSION=2.1.263
ARG CODEX_VERSION=0.153.4
# Must match .runtime/baselines/openclaw/package.json "packageManager"; corepack downloads
# a different version at run time if the checkout moves, which still works but
# costs a download on first use.
ARG PNPM_VERSION=11.15.1
# npm registry used for the global CLI installs and corepack; override with
# --build-arg NPM_REGISTRY=<mirror> if the default registry is slow for you.
ARG NPM_REGISTRY=https://registry.npmjs.org

ENV DEBIAN_FRONTEND=noninteractive

# bubblewrap is a hard requirement: eval_framework/runtime/workspace.py
# raises RuntimeError when `bwrap` is absent, so the whole agent-isolation suite
# is unrunnable without it.  uidmap ships newuidmap/newgidmap, xz-utils unpacks
# uv's CPython tarballs.
# socat is claude-code's own sandbox dependency, not ours: the CLI probes for it
# at startup and, because benchmark-settings.json sets sandbox.failIfUnavailable,
# refuses to start without it -- "sandbox is enabled but dependencies are missing:
# socat not installed ... refusing to start without a working sandbox".  It is the
# difference between the claude backend reaching a turn and exiting 1.
RUN apt-get update && apt-get install -y --no-install-recommends \
    sudo curl git ca-certificates \
    bubblewrap uidmap nftables xz-utils socat \
    && rm -rf /var/lib/apt/lists/*

# uv, installed system-wide so every user in the image shares one binary.
RUN curl -LsSf "https://astral.sh/uv/${UV_VERSION}/install.sh" \
    | env UV_INSTALL_DIR=/usr/local/bin UV_UNMANAGED_INSTALL=/usr/local/bin sh \
    && uv --version

# CPython lives under /usr/local/lib on purpose.  isolated_agent_command() binds
# only /usr, /bin, /lib, /lib64 and /etc read-only into the bwrap sandbox, so an
# interpreter installed anywhere else (e.g. /opt) would be a dangling symlink for
# every sandboxed process -- including the mail-CLI helper's `/usr/bin/env python3`.
# Keep the conventional Python entrypoint available to the benchmark runtime.
ENV UV_PYTHON_INSTALL_DIR=/usr/local/lib/uv-python
RUN uv python install "${PYTHON_VERSION}" \
    && PYBIN="$(uv python find "${PYTHON_VERSION}")" \
    && ln -sf "${PYBIN}" /usr/local/bin/python3 \
    && ln -sf "${PYBIN}" /usr/local/bin/python \
    && ln -sf "${PYBIN}" /usr/bin/python3 \
    && uv python install "${HERMES_PYTHON_VERSION}" \
    && chmod -R a+rX "${UV_PYTHON_INSTALL_DIR}" \
    && python3 --version \
    && uv python find "${HERMES_PYTHON_VERSION}"

# himalaya: the original mailbox CLI used directly by the four CLI baselines.
# Upstream
# ships prebuilt static binaries; there is no apt/pip package.
RUN set -eux; \
    case "$(uname -m)" in \
      x86_64)  HIMALAYA_ARCH=x86_64-linux ;; \
      aarch64) HIMALAYA_ARCH=aarch64-linux ;; \
      *) echo "unsupported architecture: $(uname -m)" >&2; exit 1 ;; \
    esac; \
    curl -fsSL -o /tmp/himalaya.tgz \
      "https://github.com/pimalaya/himalaya/releases/download/${HIMALAYA_VERSION}/himalaya.${HIMALAYA_ARCH}.tgz"; \
    tar -xzf /tmp/himalaya.tgz -C /tmp himalaya; \
    install -m 0755 /tmp/himalaya /usr/local/bin/himalaya; \
    rm -f /tmp/himalaya.tgz /tmp/himalaya; \
    himalaya --version

# Node goes under /usr/local for the same reason CPython does: isolated_agent_command()
# binds /usr, /bin, /lib, /lib64 and /etc, and _canonical_runtime_mounts() *drops* any
# declared runtime tree that already lives under /usr or /bin because such a tree keeps
# its host name inside the namespace.  A node under /opt would instead be re-homed to
# /opt/<backend>-runtime, and three of the four backends would need that rewrite to be
# correct; under /usr nobody needs it.
#
# /usr/bin/node is not cosmetic.  codex's namespace PATH is exactly
# ("/workspace/.benchmark/bin", "/opt/codex-runtime/bin", "/usr/bin", "/bin")
# (codex_backend.py:129-134) and the npm-installed `codex` is a JS shim whose shebang
# is `#!/usr/bin/env node`.  Because _codex_runtime_mount() sees bin/codex beside
# bin/node it derives /usr/local as the runtime tree, which is then dropped as
# already-visible -- so /opt/codex-runtime never exists and /usr/local/bin is not on
# that PATH.  Without this symlink codex dies with "env: 'node': No such file or
# directory".  claude and openclaw both list /usr/local/bin explicitly and do not care.
RUN set -eux; \
    case "$(uname -m)" in \
      x86_64)  NODE_ARCH=x64 ;; \
      aarch64) NODE_ARCH=arm64 ;; \
      *) echo "unsupported architecture: $(uname -m)" >&2; exit 1 ;; \
    esac; \
    curl -fsSL -o /tmp/node.tar.xz \
      "https://nodejs.org/dist/${NODE_VERSION}/node-${NODE_VERSION}-linux-${NODE_ARCH}.tar.xz"; \
    tar -xJf /tmp/node.tar.xz -C /usr/local --strip-components=1 --no-same-owner; \
    rm -f /tmp/node.tar.xz; \
    ln -sf /usr/local/bin/node /usr/bin/node; \
    node --version; npm --version; corepack --version

# The two agent CLIs that ship only as npm packages.  Installed globally so they land
# at /usr/local/bin/{claude,codex} -- inside /usr, per the note above -- rather than in
# a per-user nvm tree the sandbox would have to be told about.
#
# codex is a multicall binary: it re-execs itself under the name `codex-linux-sandbox`
# to build its own sandbox.  It normally publishes that alias into
# $CODEX_HOME/tmp/arg0/<random>/ and prepends it to PATH, but the benchmark permission
# profile pins PATH with `inherit = "none"`
# (codex_backend.py:823-831), so the generated alias directory is not on it and the
# sandbox fails with "bwrap: execvp codex-linux-sandbox: No such file or directory".
# Publishing the alias at a stable name on the pinned PATH is what makes
# `codex sandbox --permission-profile ...` work; /usr/bin carries it for codex's own
# namespace PATH, which omits /usr/local/bin.
RUN set -eux; \
    npm config set registry "${NPM_REGISTRY}" fetch-retries 5 fetch-retry-mintimeout 20000 fetch-retry-maxtimeout 120000; \
    npm install -g --no-fund --no-audit \
      "@anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}" \
      "@openai/codex@${CODEX_VERSION}"; \
    CODEX_REAL="$(node -e 'const{createRequire}=require("node:module");const r=createRequire("/usr/local/lib/node_modules/@openai/codex/bin/codex.js");const p=r.resolve(`@openai/codex-${process.platform}-${process.arch}/package.json`);const path=require("node:path");const fs=require("node:fs");const root=path.dirname(p);const v=path.join(root,"vendor");const t=fs.readdirSync(v)[0];const candidates=[path.join(v,t,"bin","codex"),path.join(v,t,"codex","codex")];const found=candidates.find(fs.existsSync);if(!found)process.exit(1);process.stdout.write(found)')"; \
    test -x "${CODEX_REAL}"; \
    ln -sf "${CODEX_REAL}" /usr/local/bin/codex-linux-sandbox; \
    ln -sf /usr/local/bin/codex-linux-sandbox /usr/bin/codex-linux-sandbox; \
    claude --version; codex --version; codex-linux-sandbox --help >/dev/null

# The point of this block is that the container user carries the *host* UID/GID,
# so files written into the bind mount stay owned by the host user.  A macOS host
# hands us GID 20, which ubuntu already uses for `dialout`, so reuse whatever
# group owns the GID instead of failing on groupadd.
RUN if ! getent group ${GROUP_ID} >/dev/null; then groupadd -g ${GROUP_ID} ${USER_NAME}; fi \
    && useradd -m -u ${USER_ID} -g ${GROUP_ID} -s /bin/bash ${USER_NAME} \
    && echo "${USER_NAME} ALL=(ALL) NOPASSWD:ALL" >/etc/sudoers.d/${USER_NAME} \
    && chmod 0440 /etc/sudoers.d/${USER_NAME}

# The repo is bind-mounted at $PWD, and on a macOS host $PWD/.venv is a *darwin*
# virtualenv.  Keeping the container's environment out of the mount stops the two
# from clobbering each other; UV_PROJECT_ENVIRONMENT makes `uv sync`/`uv run`
# inside the container target it as well.
ENV UV_PROJECT_ENVIRONMENT=/usr/local/lib/vo-venv
ENV PATH=/usr/local/lib/vo-venv/bin:${PATH}

COPY pyproject.toml uv.lock .python-version /opt/vo-project/

# `uv sync` is run once at build time so the image can execute the test suite
# without touching the bind mount. The runtime dependency set is intentionally
# limited to packages imported by the evaluation framework.
# pytest is installed on top because the root project does not depend on it.
RUN cd /opt/vo-project \
    && uv sync --frozen --no-install-project \
    && uv pip install --python "${UV_PROJECT_ENVIRONMENT}" pytest pytest-asyncio \
    && chown -R ${USER_ID}:${GROUP_ID} "${UV_PROJECT_ENVIRONMENT}" /opt/vo-project \
    && rm -rf /root/.cache/uv

# NOTE: the image must keep running as a non-root user.  bwrap-inside-Docker
# works here via an *unprivileged* user namespace (the user's CapEff is empty, so
# capabilities are irrelevant); see docker_run.sh for the --security-opt
# flags that make it work and why.
USER ${USER_NAME}

# Corepack must never prompt.  test_agent_filesystem_isolation.py runs
# `corepack pnpm openclaw config validate` as a subprocess with no stdin, and the
# default "do you want to download pnpm?" prompt would hang that test rather than
# fail it.  The pnpm tarball is cached into the user's COREPACK_HOME here so the
# first `corepack pnpm install` in a fresh container does not have to fetch it.
ENV COREPACK_ENABLE_DOWNLOAD_PROMPT=0
ENV COREPACK_NPM_REGISTRY=${NPM_REGISTRY}
RUN sudo corepack enable \
    && corepack prepare "pnpm@${PNPM_VERSION}" --activate \
    && pnpm --version

WORKDIR /workspace
