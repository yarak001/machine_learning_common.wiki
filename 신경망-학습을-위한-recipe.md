# 신경망 학습을 위한 recipe
1. 신경망 학습은 약간만 추상적이다.
* 많은 library와 framework가 약 30줄 정도의 놀라운 code로 실행하면 당신의 문제를 바로 해결할 수 있을것 같은 (잘못된)느낌은 준다
<pre>
<code>
>>> your_data = # 당신의 놀라운 data는 여기에 연결
>>> model = SuperCrossValidator(SuperDuper.fit, your_data, ResNet50, SGDOptimizer)
</code>
</pre>
* 이 library와 예제는 아래 requests library처럼 표준 S/W 처럼 깔끔한 API와 추상화를 할 수 있는 것 같은 인상을 줌
```
>>> r = requests.get('https://api.github.com/user', auth={'user, 'pass'})
>>> r.status_code
200
```
* 멋지다!. 용기있는 개발자는 query string, urls, GET/POST requests, HTTP connections, 기타등등을 이해해야하는 부담을 감수하고 몇줄의 code뒤의 복잡성을 숨겼음. 
* 우리가 익숙하고 기대하는 방식임. 
* 불행하게도, 신경망은 이와 같지 않음
* 바로 사용할 수 있는 그런 기술이 아님
* 저자는 [Yes you should understand backprop](https://medium.com/@karpathy/yes-you-should-understand-backprop-e2f06eab496b)에서 backpropagation을 누수 추상화(leaky abstraction)이라 부르며 이를 설명하였고, 불행히도 상황을 더 심각함
* Backprop + SGD가 마법처럼 당신읠 network를 동작하게 하진 않음, Batch norm이 마법처럼 network를 빠르게 수렴하게 하지 않음
* RNN은 마법처럼 text를 바로 plug in하게 하지 않음
* 그리고 문제를 RL(강화학습)으로 공식화 할 수 있다고 해서 꼭 그렇게 해야하는 것도 아님
* 만약 당신이 이런것들이 어떻게 동작하는지 이해하지 못하고 사용할 수 있다고 주장한다면, 당신을 실패할 것임


2. 신경망 학습은 서서히 실패한다.
* Code를 잘못 작성하거나, 구성을 잘못하면 종종 예외가 발생함.
* String에 integer를 연결하거나, 어떤 함수가 오직 3개의 인자를 받거나, import가 실패하거나, key가 존재하지 않거나, 두개 list의 element수가 같지 않거나 한 경우
* 추가적으로 특정 기능을 위한 unit test 생성은 가능함
* 이것은 단지 신경망을 학습할때 접할 수 있음
* 문벅적으로 모든것이 정확하더라도, 모든 것이 적합하게 놓여지지 않는다면, 이는 정말로 말하기가 어려움
* error 발생 가능성은 크고, 논리적이고(구문적과 받대되는), unit test는 어려움이 있음
* 예를들어, data augumentation에서 image 좌우를 flip할때 label을 flip을 잊었다고 해보자. 당신의 신경망은 내부적으로 flip된 image들을 발견하고, 좌우 flip를 추론할 수 있기 때문에 충격적이게도 잘 구동된다.
* 또는 당신의 autoregressive model은 off-by-one bug로 인해 예측값을 입력값으로 취할수 도 있음
* 또는 gradient를 clip하는 대신, loss를 clip하면 훈련 중에 이상치(outlier) 예제가 무시될 수 도 있음
* 또는 가중치를 사전학습 model로부터 초기화하고, original 평균값을 사용하지 않을 수 도 있음
* 또는 정규화 강도, 학습률, decay rate, model size등을 잘못 설정할 수도 있음
* 그러므로, 당신이 운이 좋다면, 당신의 잘못 설정된 신경망이 exception을 발생할 것임
* 대부분의 경우는 잘못된 방향으로 서서히 학습됨!!!
* 결과적으로 **"빠르고 명렬한(fast and furious)한 신경망 학습 방법은 동작하지 않고, 고통으로 이끌 것임"**
* 이제, 고통은 신경망이 잘 학습되게 만들기 위한 위한 완벽히 자연스러운 부분이지만 철처하고, 방어적이고, 편집증적이며, 기본적로 가능한 모든 것을 시각화하 데 집착함으로서 완화될 수 있다.
* 저자의 경험에 따르면 **deep learning의 성공과 가장 밀접한 관련이 있는 자질은 인내심과 세부사항에 대한 관심이다.**

## The recipe
* 위 두가지 사실에 비추어, 새로운 문제에 신경망을 적용할때 따르는 특정 process를 개발함. 위 두가지 법칙을 진지하게 받아들였음
* 특히, 단순한 것에서 복잡한 것으로 만들면서, 매 단계마다 어떤 것이 발생하고, 실험이나 조사로 issue를 검증한느 방식으로 가설을 견고하게 만들것임
* 우리가 매우 열심히 방지하려는 것은 영원히 발견할 수 없는 bug는, 오설정(misconfiguration)과 연관된 미검증된 복잡성이 한번에 도입되는 것임
* 신경망 code를 작성하는 것이 훈련하는 것과 같다면, 매우 작은 학습률과 추측을 사용하고, 전체 반복 후 full test set를 evaluate하기 원할 것임
1. Data와 하나 되기(Become one with the data)
* 신경망을 훈련하기 위한 첫 단계는 신경망 code를 일절 건드리지말고, 대신 온전히 data를 검사하는 것에서 시작함
* 저자는 이 단계는 매우 중요함. 몇 천개의 예제를 scanning하고, data 분포를 이해하고, pattern을 찾는데 매우 많은 시간을 보내는 것을 좋아함. 운이 좋게도 당신의 뇌는 이것에 매우 적합함. 중복된 예제를 발견하거나 손상된 image와 label을 찾음. data 불균형과 편향을 찾음. 전형적으로 data 분류를 위한 process에 좀 더 주의를 기울이 것이며, 이것은 결국 우리가 탐험해야할 architecture종류에 힌트를 줌. 예를들어, local feature들이 충분한가?, global context가 필요한가?, 얼마나 많은 변수들이 있고, 그것의 형태는? 어떤 변수들이 가짜이며 사전처리 되어야하는가? 공간적인 문제인가 또는 평균 pooling을 산출해야하는가? 얼마나 많은 상세 문제들이 있고, image들을 얼마나 down sampling해야하는가? label에 얼마나 많은 noise가 있는가?
* 추가적으로, 신경망은 당신의 data에 대해 효과적으로 압축되고, compile되었기 때문에, 신경망이 잘못 예측한 것과 이것이 어디로부터 왔는지 알수가 있다.
* 만약 당신의 신경망 예측이 원래 data와 일관성이 없으면, 뭔가 잘못된 것이다.
* Data에 대한 품질적인 감을 가지고 되면, search/filter/sort와 같은 당신이 생각할 수 있는 어떤 것(예를들어, label의 type, 주석의 size, 주석의 개수 등과 같은)이라도 간단한 code를 작성하고, 그것들의 분포와 outlier(이상치)을 축을 따라 시각해 보는것은 좋은 생각이다. 이상치는 특히 거의 항상 data 품질이나 전처리 bug로 인해 발견됨.

2. 훈련/평가 end-to-end 골격을 먼저 설정하고, 기준 성능을 측정하기(Set up the end-to-end training/evaluation skeleton + get dumb baselines)
* 이제 data도 이해했으니, 우리는 완전 최고의 multi-scale ASPP FPN ResNet에 다다랐고, 이 굉장한 model를 훈련시킬수 있을까요? 당연히 아니다. 그것은 고통스러운 과장입니다. 우리의 다음 과정은 전체 훈련(training) + 평가(evaluation) 골력을 설정하고, 여러 종류의 실험을 통하여 정확성에 대한 신뢰를 획득하는 것이다. 이 단계에서는 어떻게든 망칠수 없는 간단한 model을 선택하는 것이 좋다. 예를들면, 선형 분류기나 매우 작은 ConvNet 같은... 우리는 이것을 훈련하고, loss를 시각화하고, 정확도와 같은 선능 측정을 하고, model로 예측을 하고, 그리고 그 과정에서 명백한 가설로 일련의 실험을 실행한다.
이 과정의 tip과 trick:
  + Random seed를 고정(fix random seed)
    - Code를 두번 실행할 때 항상 고정된 random seed 사용은 동일한 출력을 보장함, 이는 변동 요인를 제거하고 제정신을 유지하도록 도와줌 
  + 단순화(simplify)
    - 불필요한 치장은 무력하 해라. 예를들어, 이 과정에서는 data augmentation을 명확히 꺼놓는다. Data augmentation은 후에 우리가 포함시킬 정규화 정책(regularization strategy)이지만, 핸재서는 멍청한 bug를 만들어낼 또 다른 기회일 뿐이다.
  + 평가(eval)시 중요한 숫자 추가(add significant digits to your eval)
    - test loss를 plot할때 전체(큰) test set에 대해서 평가를 실행해라. Batch에 대해서 test loss를 plot하고, tensorboard에서 이를 부드럽게 만드는 것에 의존하지 마라. 우리는 정확성을 추구하며, 제정신을 유지하기 위해 시간을 기꺼이 포기해야 한다.
  + 초기화시 loss를 검증(verify loss @ init)
    - 당신의 loss가 정확한 loss값에서 시작하도록 검증해라. 예를들어, 마지막 layer를 정확하게 초기화했다면, 촤기화시 softmax의 -log(1/n_classes)를 측정해야 한다. L2 regression이나 huber loss등에 대해서도 동일한 기본값을 도출할 수 있다.
  + 초기화를 잘(init well)
    - 마지막 layer의 가중치를 정확히 초기화하라. 예를들어, 만약 평균이 50인 일부 값들을 회귀하고 있다면, 마지막 편향을 50으로 초기하해라. 만약 긍정:부정이 1:10 비율의 불균형 dataset를 가지고 있다면, 초기화시 신경망이 0.1의 가능성을 예측할 수 있도록 logit에 편향을 설정해라. 이를 정확하게 설정하면 수렴 속도가 빨라지고, 최초 몇번의 반복에서 신경망이 기본적으로 단지 편향을 학습하는 hocky stick loss 곡선이 제거될 것이다.
  + 인간 기준(human baseline)
    - loss보다는 인간이 해석하고 check할 수 있는 성능지표를 monitoring하라(예를들어 정확도). 가능할때마다 자신의(인간) 정확도를 평가하고 그것과 비교하라. 대안으로는 test data에 두번 주석을 달아서 각 예제를 하나는 예측으로서 주석을 다른 하나는 실제값으로 주석을 달아 취급하는 것이다. 
  + 입력 독립적 기준(input-independent baseline)
    - 입력 독립적인 기준을 훈련하라(예를들어, 가장 쉬은 방법은 모든 input을 0으로 설정하는 것이다). 이것은 당신 data를 0으로 만들어 연결하는 것보다 훨씬 바는 성능을 낼것이다. 그렇지요? 다시말해, model이 입력으로부터 data를 추출하는 방법을 배우나요?
  + 한 batch를 과적합하라(overfit one batch)
    - 예를들어, 2개 정도의 작은 에제의 batch를 과적합하라. 이렇게 함으로써 model의 수용력(예를들어, layer나 filter추가)를 증가시킬 수 잇고, 가장 낮게 달성할 수 있는 loss(예를들어 0)에 접근할 수 있다는 것을 검증한다. 저자는 label과 예측값을 같은 plot으로 시각화하고, 최소 손실에 도달하면 완벽하게 이것들이 완벽하게 정렬되도록 하는 것을 선호한다. 그렇지 않다면, 어딘가에 bug가 존재하는 것이며, 다음 단계로 진행할 수 없다.
  + 감소하는 훈련 loss를 검증하라(verify decreasing training loss)
    - 장난감 같은 간단한 model로 작업을 하고 있기 때무에 이 시점에 당신의 dataset에 과소적합 되어 있을 것이다. 수용력을 조금만 늘려보아라. 자! 당신의 훈련 loss가 감소하지?
  + model 바로 직전에 시각화하라(visualize just before the net.)
    - 당신의 data를 시각화하기 분명하게 정확한 곳은 <code>y_hat = model(x)</code>(또는 Tensorflow에서 <code>sess.run</code>) 바로 앞이다. 즉, data와 label의 raw tensor를 시각화로 decoding하여 신경망으로 들어가는 것을 정확히 시각화하길 원할 것이다. 이것이 오직 "진리의 근원"이다. 저자는 셀수 없을만큼 이 과정을 거져 시간 낭비를 줄이고, data 전처리(preprocessing)와 증식(augmentation)에서의 문제점을 도출할 수 있었다.
  + 예측 역동성을 시각화하라(visualize prediction dynamics)
    - 저자는 훈련 과정동안 고정된 test batch에 대한 model 예측값을 시각화하는 것을 선호한다. 에측이 어떻게 변화는지에 대한 "역동성"은 훈련이 어떻게 진행되는지에 대한 매우 좋은 직관을 제공한다. 여러 번 신경망이 어떤 방식으로든 너무 많이 흔들려 불안정성을 드러내면 data에 맞추기 위해 "고군분투"하고 있다는 것을 느낄 수 있다. 매우 낮은 또는 매우 높은 학습률은 jitter의 양에서 쉽게 알 수 있다.
4. 정규화(Regularize)

5. 튜닝(tune)

6. 쥐어짜기(Squeeze out the juice)

### Conclusion