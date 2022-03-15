* Windows
  1. NVIDIA driver update
  2. [GPU compute capability 확인](https://developer.nvidia.com/cuda-gpus#collapse2)
  3. [GPU compute capability 호환 가능한 CUDA SDK 확인](https://en.wikipedia.org/wiki/CUDA)
  4. [원하는 CUDA SDK 설치](https://developer.nvidia.com/cuda-toolkit-archive)
  5. [CUDA SDK에 맞는 cuDNN설치](https://developer.nvidia.com/rdp/cudnn-archive)
    . 압축을 풀고 bin, lib, include file을 4번에서 설치한 CUDA SDK의 같은 directory에 복사
* Linux

`from tensorflow.python.client import device_lib`
`device_lib.list_local_devices()`

* 참고
  * https://data-newbie.tistory.com/492
  * https://m.blog.naver.com/PostView.naver?isHttpsRedirect=true&blogId=slehd219&logNo=221459958835
