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
* BERT 입력
  * A문장: Paris is a beautiful city
  * B문장: I love Paris
  * ![입력의 최종 표현](https://miro.medium.com/max/724/1*u086OuB_xgqsSTZqMHOblw.png)
    * Token Embeddig 
      * [CLS] token은 첫번째 문장의 시작 부분에 추가되며 분류 작업에 사용, [SEP] token은 모든 문장의 끝에 추가되며 문장의 끝을 나타내는 데 사용
      * Token Embedding 변수들은 사전 학습이 진행되면서 학습됨
    * Segment Embedding
      * 두 문장을 구별하는데 사용
    * Positional Embedding 
      * Transformer가 어떤 반복 mechanism도 사용하지 않고 모든 단어르 병렬로 처리하므로 단어 순서와 관련된 정보를 제공해야 하는데 이때 위치 Positional Embedding사용
  * WordPiece Tokenizer
    * BERT에서 사용하는 sub word tokenizer
    * OOV(out-of-vocabulary) 처리에 효과적
* BERT 사전 학습 전략
  * MLM(Masked Language Modeling)
    * 빈칸 채우기 task(cloze task)라고도 함
    * ![BERT](https://miro.medium.com/max/724/1*7TdPa1j3HenGRMNSzlIheg.png)
    * 언어 모델링(Language Modeling): 일반적으로 임의의 문장이 주어지고 단어의 순서대로 보면서 다음 단어를 예측하도록 model을 학습시키는 것
      * 자동 회귀 언어 모델링(Auto-regressive Language Modeling)
        * 전방 예측(Forward(left to right) prediction)
        * 후방 예측(Backwrad(right to left) prediction)
      * 자동 인코딩 언어 모델링(Auto-Encoding Language Modeling)
        * 양방향 에측을 모두 활용하여 문장 이해 측면에서 더 명확해지므로 더 정확한 결과를 제공
    * 주어진 문자에서 전체 단어의 15%를 무작위 masking하고 mask된 단어를 예측하도록 model을 학습    
      * ([MASK] token은 사전학습시에만 사용하고 fine-tuning입력에는 없으므로)사전학습과 file tuning사이에 불일치가 생기게 됨. 이를 극복하기 위해서 80-10-10규직 적용
        * 15%중 80%의 token(실제 단어)을 [MASK] token으로 교체.
        * 15%중 10%의 token(실제 단어)을 임의의 token(임의단어)로 교체
        * 15%중 10%의 token는 어떤 변경도 하지 않음
    * ![mask된 token 예측](https://miro.medium.com/max/724/1*u8Z8EJw3AXlLkMfwkKw50Q.png)
      * Mask된 token을 예측하기 위해 BERT에서 반횐된 mask된 Token R<sub>[mask]</sub>의 표현을 softmax 활성화를 통해 FFNN에 전달 후 확률 출력
  * NSP(Next Sentence Prediction)
***