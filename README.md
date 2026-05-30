# dl_create_face

## 개요

CelebA 얼굴 이미지 데이터셋을 활용해 조건부 얼굴 이미지를 생성하는 딥러닝 프로젝트입니다.  
사용자가 선택한 성별, 안경, 나이, 머리색 조건을 반영하여 새로운 얼굴 이미지를 생성하고, 생성 결과에 조건 속성이 얼마나 반영되었는지 확인할 수 있습니다.

---

## 프로토타이핑 URL
- URL
https://create-face-dl.streamlit.app/

- 보고서
https://drive.google.com/file/d/1a5E2mmFMyCso1HHBUWN_85S233nUSWLG/view?usp=sharing

---

## 주요 기능

- 조건 선택 기반 얼굴 이미지 생성
- 성별, 안경, 나이, 머리색 조건 입력 지원
- 이미지 1장 / 4장 생성 지원
- Seed 입력을 통한 재현 가능한 생성
- 분류기 기반 생성 이미지 속성 예측
- 생성 이미지와 속성별 예측 점수 시각화

---

## 데이터셋

- Source: CelebA Dataset
- Task: Conditional Face Generation
- Image Size: 64 × 64
- Condition Attributes:
  - Male
  - Eyeglasses
  - Young
  - Black_Hair
  - Blond_Hair
  - Brown_Hair

---

## Deep Learning

### 사용 모델

- Baseline: Conditional DCGAN
- Improved: Conditional DCGAN + Weighted Sampler + TTUR + Attribute Classifier

### 학습 방식

- Generator는 noise vector와 조건 벡터를 입력받아 얼굴 이미지를 생성
- Discriminator는 이미지와 조건 벡터를 함께 입력받아 real/fake 판별
- Attribute Classifier를 추가하여 생성 이미지가 입력 조건을 잘 반영하도록 보조 loss 적용
- WeightedRandomSampler를 사용해 희소 조건 조합 학습 보완
- TTUR을 적용해 Generator와 Discriminator의 학습 균형 조정

---

## 주요 실험

- Baseline Conditional DCGAN 학습
- Classifier loss weight(lambda_cls) 비교
- sampler_alpha 비교
- ttur_ratio 비교
- 조건 조합별 성능 및 시각 품질 비교

---

## 최종 성능

- Exact Match Rate: 0.5200
- Mean Attribute Accuracy: 0.9067

### 속성별 정확도

| Attribute | Accuracy |
|---|---:|
| Male | 0.96 |
| Eyeglasses | 0.96 |
| Young | 0.82 |
| Black_Hair | 0.90 |
| Blond_Hair | 0.94 |
| Brown_Hair | 0.84 |

---

## 결과 요약

Baseline 모델 대비 Improved 모델은 조건 반영 성능이 향상되었습니다.

- Baseline Exact Match Rate: 0.308
- Improved Exact Match Rate: 0.493
- 추가 학습 후 최종 Exact Match Rate: 0.5200

Weighted Sampler는 희소 조건 조합 학습에 도움을 주었고, Attribute Classifier는 입력 조건 반영 성능을 강화했습니다.  
다만 조건 반영 성능이 높아질수록 일부 이미지에서 흐림, 색상 노이즈, artifact가 증가하는 경향이 있어 조건 제어력과 시각 품질 사이의 trade-off를 확인했습니다.

---

## 설치 방법

Python 3.10 이상 환경을 권장합니다.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

---

## 실행 방법

```bash
streamlit run app.py
```

실행 후 브라우저에서 조건을 선택하고 생성 버튼을 누르면 얼굴 이미지가 생성됩니다.

---

## 주요 파일

- `app.py` : Streamlit UI
- `models/` : Generator, Discriminator, Attribute Classifier 모델 정의
- `checkpoints/` : 학습된 모델 가중치
- `generate.py` : 조건 기반 이미지 생성 로직
- `requirements.txt` : 실행 환경 패키지 목록

---

## 체크포인트

- 최종 Generator 모델 사용
- Attribute Classifier를 통한 생성 결과 검증
- Seed 입력 시 동일 조건에서 재현 가능한 이미지 생성

---

## 한계점

- 64 × 64 저해상도 이미지 생성 중심
- 일부 조건 조합에서 흐림, artifact, mode collapse 징후 존재
- classifier 기반 평가는 조건 반영 여부 확인에는 유용하지만 전체 이미지 품질을 완전히 대변하지는 못함
- final epoch와 best checkpoint의 결과가 달라 학습 후반 안정성 관리가 필요함

---

## 향후 개선 방향

- best checkpoint 선정 기준 고도화
- 조건 조합별 성능 비교 강화
- FID, LPIPS 등 이미지 품질 평가 지표 추가
- Diffusion 기반 조건부 생성 모델로 확장
- 고해상도 얼굴 이미지 생성 실험
