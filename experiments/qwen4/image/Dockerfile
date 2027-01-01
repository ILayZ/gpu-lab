# Only what the Qwen4 run uses. No PyTorch, compilers, Jupyter or nested Docker.
# SSH start script of Lium's own image, so a pod boots the way the provider expects.
FROM daturaai/dind:0.0.4@sha256:f05d51604290531dd05e5532136c5c26f58e3e748cb2ccadab995f9ae43de29d AS lium

FROM ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09 AS parts
RUN apt-get update && apt-get install -y --no-install-recommends python3
# CUDA 12.8 libraries the pinned llama.cpp build links against, from PyPI.
ADD --checksum=sha256:8ac4e771d5a348c551b2a426eda6193c19aa630236b418086020df5ba9667142 https://files.pythonhosted.org/packages/dc/61/e24b560ab2e2eaeb3c839129175fb330dfcfc29e5203196e5541a4c44682/nvidia_cublas_cu12-12.8.4.1-py3-none-manylinux_2_27_x86_64.whl /tmp/cublas.whl
ADD --checksum=sha256:adade8dcbd0edf427b7204d480d6066d33902cab2a4707dcfc48a2d0fd44ab90 https://files.pythonhosted.org/packages/0d/9b/a997b638fcd068ad6e4d53b8551a7d30fe8b404d6f1804abf1df69838932/nvidia_cuda_runtime_cu12-12.8.90-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl /tmp/cudart.whl
# The program and version Lium's PyTorch image has for encrypted volumes.
ADD --checksum=sha256:49b8c0eb0f6373b6ac99c394a52909d8478e74c08d0961527c1162967cc28c44 https://github.com/rfjakob/gocryptfs/releases/download/v2.6.1/gocryptfs_v2.6.1_linux-static_amd64.tar.gz /tmp/gocryptfs.tgz
RUN mkdir -p /out/cuda /out/bin /tmp/whl && cd /tmp/whl && \
    python3 -m zipfile -e /tmp/cublas.whl . && python3 -m zipfile -e /tmp/cudart.whl . && \
    mv nvidia/cublas/lib/libcublas.so.12 nvidia/cublas/lib/libcublasLt.so.12 nvidia/cuda_runtime/lib/libcudart.so.12 /out/cuda/ && \
    chmod 0755 /out/cuda/* && tar -xzf /tmp/gocryptfs.tgz -C /out/bin gocryptfs && chmod 0755 /out/bin/gocryptfs

FROM ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09
LABEL org.opencontainers.image.source="https://github.com/ILayZ/gpu-lab" lium.volume_encryption.enable="1"
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates curl fuse3 iproute2 libgomp1 libstdc++6 openssh-server procps python3 && \
    rm -rf /var/lib/apt/lists/* /etc/ssh/ssh_host_*
COPY --from=lium /start.sh /start.sh
COPY --from=parts /out/bin/gocryptfs /usr/local/bin/gocryptfs
COPY --from=parts /out/cuda /usr/local/cuda/lib64
ENV SHELL=/bin/bash NVIDIA_DRIVER_CAPABILITIES=all
CMD ["/start.sh"]
