# 1. Transfomer
* RNN과 LSTM은 다음 단어예측, 기계번역, text 생성등 순차적 task에 많이 사용
* 장기 의존성 문제가 있음
* RNN의 한계점은 극복하려 "Attention is all your need" 논문에서 transformer 제안
* RNN에서 사용하는 순환 방식을 사용하지 않고 순수하게 attention만 사용한 model, self attetion이라는 특수한 형태의 attention 사용
![transformer](https://miro.medium.com/max/700/1*BHzGVskWGS_3jEcYYi6miQ.png)
***
# 2. BERT 이해하기
* BERT(Bidiectional Encoder Representataion from Transformer)는 구글에서 발표한 최신 embedding model
* BERT는 문맥 기반(context-based) embedding model (Word2Vec은 문맥 독립(context-free) embedding model)
  * A문장: He got bit by Python
  * B문장: Python is my favorite programming language
  * Word2Vec가 문맥 독립 model이기 때문에 문맥과 관계없이 'python'이라는 단어에 대해서 항상 동일한 embedding제공
  * Bert는 문맥 기반 model이므로 문장의 문맥을 이해한 다음 문맥에 따라 단어 embedding 생성
  * ![Python과 다른 모든 단어의 관계](https://miro.medium.com/max/724/1*m0BA7DAarEs5_IiTxkkKIQ.png)
  * ![Python과 다른 모든 단어의 관계](https://miro.medium.com/max/724/1*lcIy1ffLYqKsBRhNYMeYsQ.png)
* BERT는 transformer model을 기반으로 하며, encoder-decoder가 있는 transfomer model과 달리 encoder만 사용
* Encoder는 multi-head attention을 사용해 문장의 각 단어의 문맥을 이해허 문장에 있는 각 단어의 문맥 표현을 출력으로 반환
  * ![BERT에 입력된 A문장의 각 단어 표현 출력](https://miro.medium.com/max/724/1*OcWONCAB8c1AeQNo1A6xDQ.png)
* BERB-base, BERT-large등 여러 구조를 지님
* BERT 사전학습
  * model이 이미 대규모 dataset에서 학습되었으므로 새 task를 위해 새로운 model로 처음부터 학습시키는 대신 사전 학습된 model을 사용하고 새로운 task에 다란 가중치를 조정(fine tuning)하는 방식을 많이 사용
  * BERT는 MLM(Masked Language Model)과 NSP(Next Sentence Prediction)으로 사전학습

***