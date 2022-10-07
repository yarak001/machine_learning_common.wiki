* Windows
  1. GPU 확인
    * nvidia-smi --query | fgrep 'Product Name'
  2. NVIDIA driver update
  3. [GPU compute capability 확인](https://developer.nvidia.com/cuda-gpus#collapse2)
  4. [GPU compute capability 호환 가능한 CUDA SDK 확인](https://en.wikipedia.org/wiki/CUDA)
  5. [원하는 CUDA SDK 설치](https://developer.nvidia.com/cuda-toolkit-archive)
  6. [CUDA SDK에 맞는 cuDNN설치](https://developer.nvidia.com/rdp/cudnn-archive)
    * 압축을 풀고 bin, lib, include file을 5번에서 설치한 CUDA SDK의 같은 directory에 복사
* Linux

`from tensorflow.python.client import device_lib`
`device_lib.list_local_devices()`

or
`python3 -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"`

* 참고
  * https://data-newbie.tistory.com/492
  * https://m.blog.naver.com/PostView.naver?isHttpsRedirect=true&blogId=slehd219&logNo=221459958835
  * https://coding-groot.tistory.com/87
