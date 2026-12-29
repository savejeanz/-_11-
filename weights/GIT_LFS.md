# Git LFS model weights

The two checkpoint files are tracked with Git LFS because each exceeds GitHub's normal Git file-size limit.

After cloning the project, ensure that Git LFS is installed and run:

```bash
git lfs install
git lfs pull
git lfs ls-files
```

The files are placed at the paths specified in [weights/README.md](README.md).
