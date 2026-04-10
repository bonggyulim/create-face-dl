import streamlit as st

from inference import generate_faces, format_condition_vector, validate_condition_vector_order


st.set_page_config(page_title="조건 선택형 얼굴 생성", layout="wide")
RESULT_IMAGE_WIDTH = 320

st.markdown(
    """
    <style>
    section[data-testid="stSidebar"] div.stButton > button p {
        font-family: inherit;
        font-size: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("조건 선택형 얼굴 이미지 생성")
st.caption("epoch_0073.pt 기반 Generator 추론 데모")

if not validate_condition_vector_order():
    st.error("조건 벡터 순서가 설정값과 일치하지 않습니다.")
    st.stop()

with st.sidebar:
    st.header("생성 조건")
    gender = st.radio("성별", ["남자", "여자"], horizontal=True)
    eyeglasses = st.radio("안경", ["안경있음", "안경없음"], horizontal=True)
    age = st.radio("나이", ["young", "old"], horizontal=True)
    hair_color = st.radio("머리색", ["갈색", "금색", "검은색"], horizontal=True)
    num_images = st.segmented_control(
        "생성 수",
        options=[1, 4],
        default=1,
        format_func=lambda x: f"{x}장",
    )
    seed_text = st.text_input("Seed (비워두면 랜덤)", value="")
    use_classifier = st.checkbox("분류기 검증 사용", value=False)
    run = st.button("실행", type="primary", use_container_width=True)

seed = None
if seed_text.strip():
    try:
        seed = int(seed_text)
    except ValueError:
        st.error("Seed에는 정수만 입력할 수 있습니다.")
        st.stop()

if run:
    with st.spinner("이미지를 생성하는 중입니다..."):
        result = generate_faces(
            gender=gender,
            eyeglasses=eyeglasses,
            age=age,
            hair_color=hair_color,
            num_images=num_images or 1,
            seed=seed,
            use_classifier=use_classifier,
        )

    st.success(f"생성 완료 | device={result.device} | seed={result.seed}")

    condition_map = format_condition_vector(result.condition_vector)
    st.subheader("조건 벡터")
    st.code("\n".join(f"{key}: {value}" for key, value in condition_map.items()))

    st.subheader("생성 결과")
    columns = st.columns(2 if len(result.images) > 1 else 1)
    for idx, image in enumerate(result.images):
        column = columns[idx % len(columns)]
        with column:
            st.image(image, caption=f"생성 이미지 {idx + 1}", width=RESULT_IMAGE_WIDTH)
            if result.classifier_scores:
                st.caption("분류기 예측")
                st.json(result.classifier_scores[idx])
else:
    st.info("조건을 선택한 뒤 `실행` 버튼을 누르면 얼굴 이미지를 생성합니다.")
