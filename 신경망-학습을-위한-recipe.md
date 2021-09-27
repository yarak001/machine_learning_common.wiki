# 신경망 학습을 위한 recipe
1. 신경망 학습은 leaky 추상적이다.
* 많은 library와 framework가 약 30줄 정도의 놀라운 code로 실행하면 당신의 문제를 바로 해결할 수 있을것 같은 (잘못된)느낌은 준다
<pre>
<code>
>>> your_data = # 당신의 놀라운 data는 여기에 연결
>>> model = SuperCrossValidator(SuperDuper.fit, your_data, ResNet50, SGDOptimizer)
</code>
</pre>
이 library와 예제는 아래 requests library처럼 표준 S/W 처럼 깔끔한 API와 추상화를 할 수 있는 것 같은 인상을 줌
```
>>> r = requests.get('https://api.github.com/user', auth={'user, 'pass'})
>>> r.status_code
200
```
멋지다!. 용기있는 개발자는 query string, urls, GET/POST requests, HTTP connections, 기타등등을 이해해야하는 부담을 감수하고 몇줄의 code뒤의 복잡성을 숨겼음. 
우리가 익숙하고 기대하는 방식임. 
불행하게도, 신경망은 이와 같지 않음

2. 신경망 학습은 서서히 실패한다.