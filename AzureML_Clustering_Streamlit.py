import streamlit as st
import pandas as pd
import requests
import json

# --- API 설정 ---
URL = st.secrets["URL"]
API_KEY = st.secrets["API_KEY"]

# --- UI 설정 ---
st.set_page_config(page_title="나의 지출 닥터", page_icon="🩺")

st.title("🩺 나의 지출 닥터")
st.markdown("### 안녕하세요! 최근 지출 현황을 바탕으로 건강검진을 시작할게요.")

with st.sidebar:
    st.header("📋 문진표 작성")
    u_purchases = st.number_input("이번 달 총 결제 금액은 얼마인가요? (원)", min_value=0, value=500000)
    u_inst_type = st.radio("주로 어떤 방식으로 결제하시나요?",
                           ["대부분 일시불", "일시불과 할부 적절히 혼합", "대부분 할부"])
    u_cash = st.number_input("현금서비스(단기대출) 이용 금액 (원)", min_value=0, value=0)
    u_limit = st.select_slider("나의 신용 한도",
                               options=[1000000, 3000000, 5000000, 10000000, 20000000], value=5000000)
    u_is_full = st.slider("한도 대비 사용량 (%)", 0, 100, 30)
    u_min_pay = st.number_input("지난달 미결제 잔액/최소입금액 (원)", min_value=0, value=0)
    u_category = st.selectbox("가장 많이 지출한 분야는 어디인가요?",
                               ['비상금 인출', '생활비 부족', '단기 대출', '가전제품', '가구', '인테리어 소품', '고가 전자기기', 
                                '편의점', '카페', '대중교통', '베이커리', '명품 브랜드', '백화점 쇼핑', '해외 직구', '고급 호텔', 
                                'OTT 구독', '통신비', '정기 배송', '멤버십 회비', '대형마트', '식료품점', '온라인 장보기', 
                                '영화/공연', '취미 용품', '외식'])

    analyze_btn = st.button("🩺 검진 결과 확인하기")

# --- Azure ML API 호출 함수 ---
def call_azure_ml(df):
    data = {
        "Inputs": {
            "input1": df.to_dict(orient='records')
        },
        "GlobalParameters": {}
    }

    body = str.encode(json.dumps(data))
    headers = {'Content-Type': 'application/json', 'Authorization': ('Bearer ' + API_KEY)}

    try:
        response = requests.post(URL, data=body, headers=headers)
        if response.status_code == 200:
            result = response.json()
            first_key = list(result['Results'].keys())[0]
            return result['Results'][first_key][0]
        else:
            st.error(f"API 호출 실패 (코드: {response.status_code})")
            st.write(response.text)
            return None
    except Exception as e:
        st.error(f"오류 발생: {e}")
        return None

# --- 분석 로직 ---
if analyze_btn:
    # 1. 지표 계산 및 가중치(10배) 적용
    inst_mapping = {"대부분 일시불": 0.1, "일시불과 할부 적절히 혼합": 0.5, "대부분 할부": 0.9}
    raw_inst_ratio = inst_mapping[u_inst_type]
    total_spend = u_purchases + u_cash
    raw_cash_ratio = u_cash / total_spend if total_spend > 0 else 0
    raw_usage_rate = u_is_full / 100.0

    converted_inst_ratio = raw_inst_ratio * 10.0
    converted_cash_ratio = raw_cash_ratio * 10.0
    converted_usage_rate = raw_usage_rate * 10.0

    # 2. 데이터프레임 생성 (금액 단위 1/1000 조정)
    api_input = pd.DataFrame({
        "PURCHASES": [float(u_purchases) / 1000.0],
        "Installment_Ratio": [float(converted_inst_ratio)],
        "Cash_Advance_Ratio": [float(converted_cash_ratio)],
        "Usage_Rate": [float(converted_usage_rate)],    
        "CREDIT_LIMIT": [float(u_limit) / 1000.0],  
        "MINIMUM_PAYMENTS": [float(u_min_pay) / 1000.0],
        "Detailed_Category": [u_category]
    })

    # 3. 컬럼 순서 고정 (모델 학습 규격 일치화)
    api_input = api_input[["PURCHASES", "Installment_Ratio", "Cash_Advance_Ratio", 
                           "Usage_Rate", "CREDIT_LIMIT", "MINIMUM_PAYMENTS", "Detailed_Category"]]

    with st.spinner('실시간 분석 중...'):
        ml_result = call_azure_ml(api_input)

    if ml_result:
        cluster_id = str(ml_result.get('Assignments', 'unknown'))
        st.success(f"분석 완료! 당신은 **{cluster_id}번 군집**에 속합니다.")
        st.divider()

        with st.chat_message("assistant", avatar="🩺"):
            if cluster_id == "2":
                st.write(f"""
                **"당신... 이대로 가면 파산이에요!"** 🩺
                지금 한도의 **{u_is_full}%**나 사용하고 계시네요. 특히 결제 방식이 **'{u_inst_type}'**이라는 건 
                미래의 당신에게 엄청난 짐을 지우고 있다는 뜻입니다. 
                이번 달 총 지출 **{u_purchases + u_cash:,}원** 중 현금 서비스 비중도 체크해보세요. 
                지금 당장 소비 습관을 교정하지 않으면 다음 달 통장 잔고는 위험합니다! ✂️
                """)
            else:
                st.write(f"""
                **"음, 나쁘지 않은 상태군요."** 🩺
                전반적으로 관리 범위 내에서 지출하고 계십니다. 
                지금처럼 일시불 위주의 건전한 소비를 이어가세요. 
                다만, 방심하는 순간 지출 괴물이 찾아올 수 있으니 조심하시고요!
                """)
        st.balloons()