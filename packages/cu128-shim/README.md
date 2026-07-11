# faiss-cuda-cu128 (deprecated)

As of 1.14.3, `faiss-cuda` itself is the CUDA 12.8 build and covers everything
this package did (plus V100/sm_70). This shim only exists so old
`faiss-cuda-cu128` pins keep resolving — it installs nothing and depends on
`faiss-cuda>=1.14.3`.

```bash
pip install faiss-cuda
```
