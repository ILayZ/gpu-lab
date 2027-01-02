# Small image for Qwen4

Not used by any rental yet. The runs still use the pinned 6.49 GB template.

| Image | To pull | Fits Qwen4 |
|---|---|---|
| `daturaai/pytorch` 2.11.0, CUDA 12.8 (used now) | 6.49 GB | yes, run 53203653135 |
| `daturaai/pytorch` 2.12.0, CUDA 13.0.2, `lium5` (newest official) | 4.93 GB | no: our llama.cpp build needs the CUDA 12 libraries |
| `daturaai/dind` 0.0.4 | 0.28 GB | no: no CUDA libraries, no `gocryptfs` |
| this one | 0.65 GB | free checks pass, never started on a GPU |

Official sizes are from Docker Hub, 2027-01-01. It shows pulls per repository, not
per tag, and does not show which image lies on which Lium node.

In the image: Ubuntu 24.04, SSH with Lium's own `/start.sh`, Python 3.12, curl,
cuBLAS and the CUDA runtime 12.8, `gocryptfs` 2.6.1 and the label
`lium.volume_encryption.enable=1`, both copied from Lium's PyTorch image, where
`/root` was mounted through `gocryptfs`. Left out: PyTorch, compilers, CUDA
headers, Jupyter, nested Docker.

`check.sh IMAGE` needs no GPU and no account: size under 1 GB, label, pod start
and SSH login, a real `gocryptfs` mount, and the pinned CUDA llama.cpp with all
libraries found except the driver's.

Still unknown: whether Lium accepts the image as a template, mounts our encrypted
volume in it, and how long a node takes to pull it.
