* error 처리
  * NotImplementedError: Cannot convert a symbolic Tensor to a numpy array
     > 이 에러는 numpy 1.20 버전일 때 발생한다고 한다. 해결 방법은 numpy 1.19 버전으로 다운그레이드 해주면 된다. > pip install numpy==1.19.5
  * CUDNN_STATUS_EXECUTION_FAILED
     > GPU memory 문제인듯, tf.compat.v1.ConfigProto()의 .gpu_options.allow_growth와 gpu_options.per_process_gpu_memory_fraction를 동시에 사용?
     > model의 batch_size등을 수정하여 구동시켜 본다.



