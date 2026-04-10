# dl_create_face

조건을 선택해 얼굴 이미지를 생성하는 Streamlit 기반 데모 프로젝트입니다.  
사전 학습된 Generator 체크포인트를 사용해 이미지를 만들고, 필요하면 속성 분류기로 결과를 함께 확인할 수 있습니다.

## 가정

- 현재 프로젝트의 실행 진입점은 `app.py`입니다.
- 생성용 체크포인트 `epoch_0073.pt`와 분류기 체크포인트 `attr_classifier_attr_classifier_20260408.pt`가 프로젝트 루트에 있어야 합니다.

## 요구 사항

- Python 3.10 이상 권장
- `requirements.txt`에 있는 패키지 설치

## 설치

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 실행

```bash
streamlit run app.py
```

실행 후 사이드바에서 아래 조건을 선택할 수 있습니다.

- 성별
- 안경 여부
- 나이
- 머리색
- 생성 이미지 수
- 시드 값
- 분류기 검증 사용 여부

## 주요 파일

- `app.py`: Streamlit UI
- `inference.py`: 조건 벡터 생성, 모델 로드, 이미지 생성 로직
- `model.py`: Generator / AttributeClassifier 정의
- `config.py`: 체크포인트 경로와 입력 속성 설정
- `requirements.txt`: 의존성 목록
- `create_face.ipynb`: 실험용 노트북

## 체크포인트 파일

- `epoch_0073.pt`: 얼굴 생성용 Generator 가중치
- `attr_classifier_attr_classifier_20260408.pt`: 속성 분류기 가중치

## 참고

- GPU가 있으면 CUDA를 우선 사용하고, 없으면 CPU로 실행됩니다.
- 체크포인트 파일이 없으면 실행 시 모델 로드에 실패합니다.
