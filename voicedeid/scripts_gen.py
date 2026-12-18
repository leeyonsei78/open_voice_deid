"""보험 상담 가상 대본 생성기.

- 모든 대본·이름·번호·주소·병력·직업 표현은 **100% 허구(합성)** 다.
  실제 상담 전화나 실제 개인정보는 포함하지 않으며, 값들은 모두 명백히 가짜인 풀에서 고른다
  (예: 홍길동, 010-1234-5678, 000101-0000000, 가상구 허구로 123).
- seed 결맹적(같은 seed → 같은 대본).
- 대본 템플릿과 화자 단위로 train/dev/test split 이 겹치지 않는다.
  - 템플릿: core v1(문장 세트 1) → train, core v2(문장 세트 2) → test
  - 화자 id: spk_{split}_{번호}_{a|c}
- 비식별 대상 4분류(개인정보·고유식별정보·개인신용정보·병력정보)를 모두 포함.
- 번호·금액류는 말로 표현되는 형태("공일공에 일이삼사오육칠팔", "삼백오십만 원")와
  숫자 형태("010-1234-5678", "350만원")를 모두 지원.
- 상담 유형 라벨(U2)·비대상 정답 텍스트(U1 CER용)·화자 프로필(성별·연령대, 하위 분석용)을 함께 만든다.
"""
from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass, field

from .ko_text import parse_amount_text, spoken_digits
from .schema import Category, Dialogue, GoldItem, SpeakerProfile, Turn

FICTIONAL_NOTICE = (
    "모든 대본·이름·번호·주소는 100% 허구(합성)이며 실제 상담 음성·실제 개인정보가 아니다."
)

# ---------------------------------------------------------------------------
# 상담 유형 (U2 라벨)
# ---------------------------------------------------------------------------
CONSULTATION_TYPES: dict[str, str] = {
    "claim": "보험금_청구",
    "loan": "대출_문의",
    "change": "계약_변경",
    "maturity": "만기_안내",
    "coverage": "보장_점검",
}

# ---------------------------------------------------------------------------
# 허구 값 풀 — 모두 명백히 가짜인 값만 쓴다 (실제 개인정보 금지)
# ---------------------------------------------------------------------------
NAMES = ["홍길동", "이몽룡", "성춘향", "심청이", "임꺽정", "장보고", "전우치", "박문수", "김삿갓", "방자"]

# 010-1234-5678 같은 전형적 '가짜 전화번호' 자리만 쓴다.
PHONES = [
    "010-1234-5678",
    "010-2345-6789",
    "010-3456-7890",
    "010-4567-8901",
    "010-9876-5432",
    "010-8765-4321",
    "010-1111-2222",
    "010-2222-3333",
    "010-3333-4444",
    "010-4444-5555",
]
# 뒤 7자리가 0이라 실제 발급될 수 없는 가짜 주민등록번호.
RRNS = [
    "000101-0000000",
    "000202-0000000",
    "000303-0000000",
    "000404-0000000",
    "000505-0000000",
    "000606-0000000",
]
ADDRESSES = [
    "가상구 허구로 123",
    "예시구 상상로 45",
    "모형시 가짜길 67",
    "가상시 허구대로 890",
    "예시구 공상로 12",
]
CARDS = ["1234-5678-9012-3456", "4321-8765-4321-4321", "1111-2222-3333-4444", "5555-6666-7777-8888"]
ACCOUNTS = ["110-123-456789", "123-45-678901", "123456-78-901234", "110-234-567890", "123-45-678902"]
INCOMES = ["320만원", "280만원", "450만원", "3,600만원", "5,200만원", "250만원"]
LOAN_AMOUNTS = ["500만원", "300만원", "1,000만원", "800만원", "200만원", "700만원"]
# 보험료(premium): 숫자형과 수사형(한국어 금액 표기)을 섞어 쓴다
PREMIUM_VALUES: list[tuple[str, str]] = [
    ("120,000원", "십이만 원"),
    ("85,000원", "팔만 오천 원"),
    ("150,000원", "십오만 원"),
    ("96,000원", "구만 육천 원"),
    ("75,000원", "칠만 오천 원"),
]
# 보험금·환급금(payout): 숫자형과 수사형을 섞어 쓴다
PAYOUT_VALUES: list[tuple[str, str]] = [
    ("350만원", "삼백오십만 원"),
    ("1,250,000원", "백이십오만 원"),
    ("380만원", "삼백팔십만 원"),
    ("2,600,000원", "이백육십만 원"),
    ("420만원", "사백이십만 원"),
    ("12만 3천 원", "십이만 삼천 원"),
]
DISEASES = ["갑상선암", "디스크", "고혈압", "위암", "유방암", "당뇨병", "협심증", "천식", "우울증", "관절염", "백내장", "고지혈증"]
SURGERIES = ["수술", "절제술", "항암치료", "스텐트삽입"]
MEDICATIONS = ["메트포르민", "혈압약", "인슐린", "스타틴", "아스피린", "진통제", "항우울제", "수면제"]
TESTS = ["MRI", "CT", "내시경", "조직검사", "혈액검사", "초음파", "심전도", "투석"]
WORKPLACES = ["교장", "교사", "간호사", "공무원", "경찰관", "소방관", "자영업", "회사원", "은행원", "약사"]
FAMILIES = ["시어머니", "장인어른", "계부", "계모"]
RARE_EVENTS = ["교통사고", "산재", "파산", "개인회생", "이민", "입양"]
# 사전(lexicon)에 없는, 문맥으로만 알 수 있는 개인정보 표현 (탐지 재현율 한계를 드러내기 위한 사례)
RARE_EVENTS_OPEN = ["뉴스에 나온 그 사건", "동네에서 크게 난 그 일"]


@dataclass(frozen=True)
class SlotSpec:
    slot: str
    category: Category
    subtype: str
    is_number: bool


SLOT_SPECS: dict[str, SlotSpec] = {
    # 개인정보 (개인정보 보호법 제2조)
    "name": SlotSpec("name", Category.PERSONAL_INFO, "name", False),
    "phone": SlotSpec("phone", Category.PERSONAL_INFO, "phone", True),
    "address": SlotSpec("address", Category.PERSONAL_INFO, "address", False),
    "workplace": SlotSpec("workplace", Category.PERSONAL_INFO, "workplace", False),
    "family": SlotSpec("family", Category.PERSONAL_INFO, "family", False),
    "rare_event": SlotSpec("rare_event", Category.PERSONAL_INFO, "rare_event", False),
    "rare_event_open": SlotSpec("rare_event_open", Category.PERSONAL_INFO, "rare_event_open", False),
    # 고유식별정보 (개인정보 보호법 시행령 제19조)
    "rrn": SlotSpec("rrn", Category.UNIQUE_ID, "rrn", True),
    # 개인신용정보 (신용정보법 제2조 제1호의3다목: 보험계약·보험금 청구·지급 정보, 금액 포함)
    "card": SlotSpec("card", Category.CREDIT_INFO, "card", True),
    "account": SlotSpec("account", Category.CREDIT_INFO, "account", True),
    "income": SlotSpec("income", Category.CREDIT_INFO, "amount", True),
    "loan_amount": SlotSpec("loan_amount", Category.CREDIT_INFO, "amount", True),
    "premium": SlotSpec("premium", Category.CREDIT_INFO, "premium", True),
    "payout": SlotSpec("payout", Category.CREDIT_INFO, "payout", True),
    "card_debt": SlotSpec("card_debt", Category.CREDIT_INFO, "card_debt", False),
    "loan_term": SlotSpec("loan_term", Category.CREDIT_INFO, "loan", False),
    # 병력정보
    "disease": SlotSpec("disease", Category.MEDICAL, "disease", False),
    "surgery": SlotSpec("surgery", Category.MEDICAL, "surgery", False),
    "medication": SlotSpec("medication", Category.MEDICAL, "medication", False),
    "test": SlotSpec("test", Category.MEDICAL, "test", False),
}


# ---------------------------------------------------------------------------
# 대본 코어 (문장 세트 v1 = train, v2 = test) — 100% 허구
# ---------------------------------------------------------------------------
CORES: dict[str, dict[str, list[tuple[str, str]]]] = {
    "claim": {
        "v1": [
            ("agent", "안녕하세요, 라이나생명 상담센터입니다. 보험금 청구 관련해서 문의 주셨는데 맞으실까요?"),
            ("customer", "네, 지난달에 입원했다가 퇴원해서 보험금을 청구하려고요."),
            ("agent", "본인 확인을 위해 성함과 주민등록번호를 말씀해 주세요."),
            ("customer", "성함은 {name}이고 주민등록번호는 {rrn}입니다."),
            ("agent", "연락처는 {phone}으로 등록되어 있는데 맞으세요? 진단서에는 {disease} 진단을 받고 {surgery} 받으셨다고 되어 있네요."),
            ("customer", "네 맞아요. 지금 {medication} 복용 중이고 {test}도 받았어요."),
            ("agent", "보험금은 {payout} 정도로 예상되고, 고객님 명의 {account} 계좌로 입금해 드리면 될까요?"),
            ("customer", "네, 주소는 {address}이지만 이사 간 지 얼마 안 돼서 서류가 걱정되네요."),
            ("agent", "모바일로 안내드릴게요. 지금 하고 계신 일은 뭐예요?"),
            ("customer", "네, {workplace} 일을 하고 있어요. 집에 {family}도 계셔서 서류 준비가 쉽지 않네요."),
            ("agent", "소득 확인도 필요한데, 월 소득은 {income} 정도로 보시면 될까요? 월 보험료는 {premium}으로 납입되고 있어요."),
            ("customer", "네, 작년에 {rare_event}를 겪어서 소득이 들쭉날쭉해요."),
            ("agent", "접수는 오늘 바로 도와드리겠습니다. 진단서와 영수증을 보내 주세요."),
        ],
        "v2": [
            ("agent", "고객님 안녕하세요, 라이나생명 보험금 청구 접수 담당입니다."),
            ("customer", "네, 며칠 전에 다쳤는데 실손 보험금을 청구하고 싶어요."),
            ("agent", "네, 접수를 도와드리겠습니다. 먼저 성함과 주민등록번호를 말씀해 주세요."),
            ("customer", "성함은 {name}입니다. 주민등록번호는 {rrn}이고 전화번호는 {phone}이고요."),
            ("agent", "감사합니다. 병원에서 {disease} 진단을 받고 {test} 받으셨다고 들었어요."),
            ("customer", "네, {surgery} 받았고 지금은 {medication} 먹고 있어요."),
            ("agent", "청구하실 계좌번호를 알려주세요. 보험금은 {payout} 정도로 예상돼요."),
            ("customer", "{account} 계좌로 받을게요. 주소는 {address}입니다."),
            ("agent", "지금 일하고 계신 곳이 있으세요?"),
            ("customer", "네, {workplace} 일을 하고 있어요. 그런데 {family}도 계셔서 서류 준비가 쉽지 않네요."),
            ("agent", "지난번에 받으신 {loan_amount} {loan_term}은 이번 청구와 별도로 상환됩니다."),
            ("customer", "네, 그건 조금씩 갚고 있어요. 몇 년 전에 {rare_event_open}이 있었어요."),
            ("agent", "접수 완료되면 문자로 안내드리겠습니다. 월 보험료는 {premium}이에요."),
        ],
    },
    "loan": {
        "v1": [
            ("agent", "안녕하세요, 라이나생명 상담센터입니다. 대출 상품 문의로 연락 주셨나요?"),
            ("customer", "네, 보험계약대출을 좀 알아보려고요."),
            ("agent", "네, 본인 확인을 위해 성함과 주민등록번호를 말씀해 주세요."),
            ("customer", "성함은 {name}이고 주민등록번호는 {rrn}입니다. 전화번호는 {phone}이에요."),
            ("agent", "확인되었습니다. 대출 가능 금액은 {loan_amount} 정도입니다."),
            ("customer", "생각보다 적네요. 월 소득은 {income} 정도인데 한도가 늘어날 수 있나요?"),
            ("agent", "최근에 돈을 늦게 갚은 적이 있으시면 심사가 어려울 수 있어요."),
            ("customer", "사실 {card_debt}이 두 달 밀려 있어서 고민이에요. 작년에 {disease} 진단을 받고 {surgery} 받아서 지출이 컸어요."),
            ("agent", "네, 지금 {medication} 복용 중이시면 그 내용도 확인해야 합니다."),
            ("customer", "네, 매일 먹고 있어요. {account} 계좌로 입금해 주세요."),
            ("agent", "일하시는 곳과 주소도 확인할게요. 지금은 월 보험료 {premium}을 납입하고 계시네요."),
            ("customer", "{workplace} 일을 하고 있고 주소는 {address}입니다. 집에 {family}도 계셔서 대출이 꼭 필요해요."),
            ("agent", "네, 안내드린 대로 진행해 보겠습니다."),
        ],
        "v2": [
            ("agent", "고객님 안녕하세요, 라이나생명 대출 상담 창구입니다. 무엇을 도와드릴까요?"),
            ("customer", "급하게 돈이 필요해서 보험 관련 대출을 알아보고 있어요."),
            ("agent", "네, 본인 확인부터 하겠습니다. 성함과 주민등록번호를 불러주세요."),
            ("customer", "성함은 {name}이고 주민등록번호는 {rrn}입니다."),
            ("agent", "조회해 보니 대출 가능 금액은 {loan_amount}이에요. 최근 소득은 얼마나 되시나요?"),
            ("customer", "월 {income} 정도 받고 있어요. 예전에 은행에서 빌린 돈은 다 갚았어요."),
            ("agent", "병원 치료 때문에 지출이 크셨다고요?"),
            ("customer", "네, {disease} 진단을 받고 {surgery} 받아서 지금도 {medication} 먹고 있어요."),
            ("agent", "입금받으실 계좌를 알려주세요."),
            ("customer", "{account} 계좌로 받을게요. 연락처는 {phone}입니다."),
            ("agent", "주소와 재직 정보도 확인할게요. 보험료는 {premium}씩 납입되고 있어요."),
            ("customer", "주소는 {address}이고 {workplace} 일을 하고 있어요. 얼마 전에 {rare_event}를 겪어서 급하게 돈이 필요해요."),
            ("agent", "네, 가능한 범위에서 안내드리겠습니다."),
        ],
    },
    "change": {
        "v1": [
            ("agent", "안녕하세요, 라이나생명 상담센터입니다. 계약 변경 문의로 연락 주셨나요?"),
            ("customer", "네, 이사 가서 주소를 바꾸고 싶어요."),
            ("agent", "네, 주소 변경 접수를 도와드리겠습니다. 성함은 어떻게 되세요?"),
            ("customer", "성함은 {name}이고 새 주소는 {address}입니다."),
            ("agent", "연락처도 바뀌셨나요?"),
            ("customer", "네, 전화번호는 {phone}으로 바뀌었어요."),
            ("agent", "본인 확인을 위해 주민등록번호를 불러주세요."),
            ("customer", "{rrn}입니다."),
            ("agent", "감사합니다. 안내금을 받으실 계좌도 변경하시겠어요? 지금 납입 중인 보험료는 {premium}이에요."),
            ("customer", "네, {account} 계좌로 바꿔 주세요. 월 소득은 {income} 정도로 그대로예요."),
            ("agent", "혹시 최근에 병원 진료를 받으신 적이 있나요?"),
            ("customer", "작년에 {disease} 진단을 받고 {medication} 복용 중이에요."),
            ("agent", "직업이 바뀌면 알려주셔야 해요."),
            ("customer", "지금은 {workplace} 일을 하고 있어요. 작년에 {rare_event}를 겪은 뒤로 일을 옮겼어요."),
            ("agent", "변경 접수 완료되면 안내 문자를 보내드릴게요."),
        ],
        "v2": [
            ("agent", "고객님 안녕하세요, 라이나생명 계약 변경 담당입니다."),
            ("customer", "결제 계좌를 바꾸려고 전화드렸어요."),
            ("agent", "네, 도와드리겠습니다. 성함과 전화번호를 말씀해 주세요."),
            ("customer", "성함은 {name}이고 전화번호는 {phone}입니다."),
            ("agent", "주소는 등록된 곳 그대로인가요?"),
            ("customer", "아니요, 주소는 {address}로 바뀌었어요."),
            ("agent", "새 계좌 번호를 알려주세요."),
            ("customer", "{account} 계좌로 해 주세요."),
            ("agent", "본인 확인을 위해 주민등록번호를 말씀해 주세요."),
            ("customer", "{rrn}입니다."),
            ("agent", "변경 전에 확인할 게 있는데, 지금 하시는 일이 뭐예요?"),
            ("customer", "네, {workplace} 일을 하고 있어요. 두 달 전에 {surgery} 받아서 일하는 날이 줄었어요."),
            ("agent", "소득에는 변화가 없으신가요? 월 보험료는 {premium}이 그대로 나가고 있어요."),
            ("customer", "월 {income} 정도로 같아요. 집에 {family}도 계셔서 돈 쓸 곳이 많아요."),
            ("agent", "접수 완료되었습니다."),
        ],
    },
    "maturity": {
        "v1": [
            ("agent", "안녕하세요, 라이나생명 상담센터입니다. 다음 달 만기일을 앞두고 계셔서 안내드리려고 연락드렸어요."),
            ("customer", "아, 네. 만기 환급금을 받을 수 있다고 들었어요."),
            ("agent", "네, 맞습니다. 먼저 본인 확인을 위해 성함과 주민등록번호를 말씀해 주세요."),
            ("customer", "성함은 {name}이고 주민등록번호는 {rrn}입니다."),
            ("agent", "감사합니다. 연락처는 {phone}이 맞으실까요?"),
            ("customer", "네, 맞아요. 환급금은 얼마 정도 되나요?"),
            ("agent", "예상 환급금은 {payout} 정도이고, 받으실 계좌는 {account}로 되어 있네요."),
            ("customer", "네, 지난달에 {loan_amount} {loan_term}을 받았는데 상계되나요?"),
            ("agent", "네, 상계 처리됩니다. 주소는 {address}로 되어 있네요."),
            ("customer", "네, 맞아요. 요즘 {disease} 때문에 {medication} 복용 중이에요."),
            ("agent", "걱정 마세요. 방문 없이 받으실 수 있습니다. 지금 하시는 일이 있으세요?"),
            ("customer", "네, {workplace} 일을 하고 있어요. 집에 {family}도 계셔서 만기금을 보태려고요."),
            ("agent", "만기일 전에 안내 문자를 드리겠습니다."),
        ],
        "v2": [
            ("agent", "고객님 안녕하세요, 라이나생명 만기 안내 담당입니다. 다가오는 만기일에 대해 말씀드리려고요."),
            ("customer", "네, 환급금 받는 방법을 알고 싶어요."),
            ("agent", "성함과 주민등록번호, 전화번호를 말씀해 주세요."),
            ("customer", "성함은 {name}이고 주민등록번호는 {rrn}입니다. 전화번호는 {phone}입니다."),
            ("agent", "주소지가 {address}로 되어 있는데 맞으시죠? 매달 납입하시는 보험료는 {premium}이에요."),
            ("customer", "네, 맞아요. 요즘 {disease} 진단을 받고 {surgery} 받아서 몸이 안 좋아요."),
            ("agent", "혹시 지금 복용 중인 약이 있으신가요?"),
            ("customer", "네, {medication} 복용 중이에요."),
            ("agent", "예상 환급금은 {payout}이고, 약정하신 {account} 계좌로 입금됩니다."),
            ("customer", "좋아요. 월 소득은 {income} 정도이고 빚은 없어요."),
            ("agent", "남아 있는 대출이 있으면 먼저 상환됩니다."),
            ("customer", "네, 지난번에 받은 {loan_amount} 대출을 갚아야 해요."),
            ("agent", "직장 정보도 갱신해 주세요. 지금 하시는 일이 뭐예요?"),
            ("customer", "{workplace} 일을 하고 있어요."),
            ("agent", "안내 완료되었습니다."),
        ],
    },
    "coverage": {
        "v1": [
            ("agent", "안녕하세요, 라이나생명 상담센터입니다. 가입하신 보장 내용을 점검해 드리려고 연락드렸어요."),
            ("customer", "아, 네. 특약 갱신된다고 해서 궁금했어요."),
            ("agent", "네, 지금 보장과 보험료를 확인하겠습니다. 성함과 주민등록번호, 전화번호를 말씀해 주세요."),
            ("customer", "성함은 {name}이고 주민등록번호는 {rrn}입니다. 전화번호는 {phone}입니다."),
            ("agent", "주소는 {address}로 되어 있네요. 변경된 사항은 없으신가요?"),
            ("customer", "없어요. 그런데 작년에 {disease} 진단을 받아서 보장이 되는지 궁금해요."),
            ("agent", "진단을 받고 {surgery}까지 하셨다면 관련 담보를 확인해 봐야 해요."),
            ("customer", "네, 지금 {medication} 복용 중이에요."),
            ("agent", "현재 설정된 자동이체 계좌는 {account}입니다. 등록된 카드번호는 {card}이고요. 월 보험료는 {premium}이에요."),
            ("customer", "네, 월 소득은 {income} 정도라서 보험료가 오르면 부담돼요."),
            ("agent", "지금 하시는 일이 있으세요?"),
            ("customer", "{workplace} 일을 하고 있어요. 집에 {family}도 계셔서 가족 보장도 늘려야 해요."),
            ("agent", "점검 결과는 문자로 정리해서 보내드리겠습니다."),
        ],
        "v2": [
            ("agent", "고객님 안녕하세요, 라이나생명 보장 점검 담당입니다."),
            ("customer", "네, 가입한 보험의 특약 내용을 다시 보고 싶어요."),
            ("agent", "성함과 주민등록번호를 말씀해 주세요."),
            ("customer", "성함은 {name}이고 주민등록번호는 {rrn}입니다."),
            ("agent", "네, 확인되었습니다. 현재 월 보험료는 {premium}이고, 갱신형 특약이 포함되어 있어 조정될 수 있어요."),
            ("customer", "얼마나 오르는지 걱정돼요. 월 소득은 {income} 정도인데 부담될까 봐요."),
            ("agent", "병원 진료 이력이 있으면 담보 확인에 필요할 수 있어요."),
            ("customer", "작년에 {disease} 진단을 받고 {test} 받았어요. 지금은 {medication} 복용 중이에요."),
            ("agent", "네, 그 내용 참고하겠습니다. 연락처는 {phone}이 맞으세요?"),
            ("customer", "네, 맞아요. 안내금 받을 계좌는 {account}입니다. 결제에 쓰는 카드번호는 {card}이고요."),
            ("agent", "가족 관계에서 보장 대상이 바뀌었는지 확인할게요."),
            ("customer", "네, 집에 {family}도 계셔서 가족 보장도 같이 늘려야 해요."),
            ("agent", "지금 하시는 일은 뭐예요?"),
            ("customer", "{workplace} 일을 하고 있어요."),
            ("agent", "알겠습니다. 정리해서 연락드릴게요."),
        ],
    },
}


# ---------------------------------------------------------------------------
# 템플릿
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DialogueTemplate:
    template_id: str
    type_code: str
    consultation_type: str
    core: str        # "v1" | "v2"
    profile: int     # 0: 전화번호 말형·주민번호 숫자형 / 1: 전화번호 숫자형·주민번호 말형
    split: str       # "train" | "test"
    turns: tuple[tuple[str, str], ...]


def build_templates() -> list[DialogueTemplate]:
    """템플릿 목록. core v1 → train, core v2 → test (문장 세트가 겹치지 않는다)."""
    out: list[DialogueTemplate] = []
    for code, ctype in CONSULTATION_TYPES.items():
        for core in ("v1", "v2"):
            split = "train" if core == "v1" else "test"
            for profile in (0, 1):
                tid = f"{code}_{core}_p{profile}"
                out.append(
                    DialogueTemplate(
                        template_id=tid,
                        type_code=code,
                        consultation_type=ctype,
                        core=core,
                        profile=profile,
                        split=split,
                        turns=tuple(CORES[code][core]),
                    )
                )
    return out


TEMPLATES: list[DialogueTemplate] = build_templates()


def templates_for_split(split: str) -> list[DialogueTemplate]:
    ts = [t for t in TEMPLATES if t.split == split]
    if not ts:
        raise ValueError(f"split '{split}' 에 해당하는 템플릿이 없다 (가능: train, test)")
    return ts


# ---------------------------------------------------------------------------
# 슬롯 값 만들기
# ---------------------------------------------------------------------------
def _stable_int(*parts: object) -> int:
    h = hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


def _spoken_phone(digits: str) -> str:
    # '010' + 8자리 → "공일공에 일이삼사오육칠팔"
    return spoken_digits(digits[:3]) + "에 " + spoken_digits(digits[3:])


def _spoken_rrn(digits: str) -> str:
    return spoken_digits(digits[:6]) + "에 " + spoken_digits(digits[6:])


def _choose_slot(slot: str, rng: random.Random, profile: int) -> tuple[str, str, str]:
    """(surface, canonical, form) 반환."""
    if slot == "name":
        v = rng.choice(NAMES)
        return v, v, "text"
    if slot == "phone":
        p = rng.choice(PHONES)
        digits = p.replace("-", "")
        if profile == 0:
            return _spoken_phone(digits), digits, "spoken"
        return p, digits, "digits"
    if slot == "rrn":
        r = rng.choice(RRNS)
        digits = r.replace("-", "")
        if profile == 1:
            return _spoken_rrn(digits), digits, "spoken"
        return r, digits, "digits"
    if slot == "address":
        v = rng.choice(ADDRESSES)
        return v, v, "text"
    if slot == "card":
        v = rng.choice(CARDS)
        return v, v.replace("-", ""), "digits"
    if slot == "account":
        v = rng.choice(ACCOUNTS)
        return v, v.replace("-", ""), "digits"
    if slot == "income":
        v = rng.choice(INCOMES)
        return v, str(parse_amount_text(v)), "digits"
    if slot == "loan_amount":
        v = rng.choice(LOAN_AMOUNTS)
        return v, str(parse_amount_text(v)), "digits"
    if slot == "premium":
        idx = rng.randrange(len(PREMIUM_VALUES))
        digit_s, spoken_s = PREMIUM_VALUES[idx]
        if (idx + profile) % 2 == 0:
            return digit_s, str(parse_amount_text(digit_s)), "digits"
        return spoken_s, str(parse_amount_text(spoken_s)), "spoken"
    if slot == "payout":
        idx = rng.randrange(len(PAYOUT_VALUES))
        digit_s, spoken_s = PAYOUT_VALUES[idx]
        if (idx + profile) % 2 == 0:
            return digit_s, str(parse_amount_text(digit_s)), "digits"
        return spoken_s, str(parse_amount_text(spoken_s)), "spoken"
    if slot == "card_debt":
        return "카드값", "카드값", "text"
    if slot == "loan_term":
        return "약관대출", "약관대출", "text"
    if slot == "disease":
        v = rng.choice(DISEASES)
        return v, v, "text"
    if slot == "surgery":
        v = rng.choice(SURGERIES)
        return v, v, "text"
    if slot == "medication":
        v = rng.choice(MEDICATIONS)
        return v, v, "text"
    if slot == "test":
        v = rng.choice(TESTS)
        return v, v, "text"
    if slot == "workplace":
        v = rng.choice(WORKPLACES)
        return v, v, "text"
    if slot == "family":
        v = rng.choice(FAMILIES)
        return v, v, "text"
    if slot == "rare_event":
        v = rng.choice(RARE_EVENTS)
        return v, v, "text"
    if slot == "rare_event_open":
        v = rng.choice(RARE_EVENTS_OPEN)
        return v, v, "text"
    raise KeyError(f"알 수 없는 슬롯: {slot}")


_PLACEHOLDER_RE = re.compile(r"\{([a-z_]+)\}")

# edge-tts 한국어 보이스(2026-12 기준 제공되는 3종). 화자 구분은 speaker_id 해시 기반 rate/pitch 미세 변형으로 보완한다.
_VOICES_F = ["ko-KR-SunHiNeural"]
_VOICES_M = ["ko-KR-InJoonNeural", "ko-KR-HyunsuMultilingualNeural"]
_AGE_GROUPS_CUSTOMER = ["20s", "30s", "40s", "50s", "60s"]
_AGE_GROUPS_AGENT = ["20s", "30s", "40s"]


def mock_band_center(k: int, n_bands: int = 24, fmin: float = 250.0, fmax: float = 5200.0) -> float:
    """mock 음색용 밴드 중심 주파수 (SpectralEmbedder 의 로그 밴드와 같은 좌표)."""
    import math
    e0 = fmin * (fmax / fmin) ** (k / n_bands)
    e1 = fmin * (fmax / fmin) ** ((k + 1) / n_bands)
    return round(math.sqrt(e0 * e1), 2)


def _make_speakers(dialogue_id: str, split: str, idx: int, rng: random.Random) -> list[SpeakerProfile]:
    """화자 2명(상담사·고객). speaker_id 에 split 이 들어가 split 간 화자가 겹치지 않는다."""
    profiles: list[SpeakerProfile] = []
    for role, serial in (("agent", 0), ("customer", 1)):
        k = _stable_int(split, idx, role, serial)
        gender = "F" if (k % 2 == 0) else "M"
        ages = _AGE_GROUPS_AGENT if role == "agent" else _AGE_GROUPS_CUSTOMER
        age = ages[(k >> 3) % len(ages)]
        voices = _VOICES_F if gender == "F" else _VOICES_M
        voice = voices[(k >> 7) % len(voices)]
        # mock 음색용 포먼트(합성 전용, 실제 화자 특성 아님): 화자마다 다른 밴드 두 곳을 공명시켜 구분 가능하게 한다
        n_b = 24
        k1 = int(k % n_b)
        k2 = (k1 + 5 + int((k >> 11) % (n_b - 10))) % n_b
        f1 = mock_band_center(k1, n_b)
        f2 = mock_band_center(k2, n_b)
        profiles.append(
            SpeakerProfile(
                speaker_id=f"spk_{split}_{idx:03d}_{'a' if role == 'agent' else 'c'}",
                role=role,
                gender=gender,
                age_group=age,
                voice=voice,
                mock_f1=float(f1),
                mock_f2=float(f2),
            )
        )
    return profiles


def _fill_turn(
    pattern: str,
    rng: random.Random,
    profile: int,
    dialogue_id: str,
    turn_id: str,
    speaker_id: str,
) -> tuple[str, list[GoldItem]]:
    """패턴의 {slot} 을 허구 값으로 채우고, 글자 위치가 기록된 GoldItem 을 만든다."""
    parts: list[str] = []
    items: list[GoldItem] = []
    cursor = 0
    for m in _PLACEHOLDER_RE.finditer(pattern):
        parts.append(pattern[cursor:m.start()])
        slot = m.group(1)
        spec = SLOT_SPECS[slot]
        surface, canonical, form = _choose_slot(slot, rng, profile=profile)
        char_start = sum(len(p) for p in parts)
        parts.append(surface)
        char_end = char_start + len(surface)
        items.append(
            GoldItem(
                item_id="",
                dialogue_id=dialogue_id,
                category=spec.category,
                subtype=spec.subtype,
                surface=surface,
                canonical=canonical,
                is_number=spec.is_number,
                turn_id=turn_id,
                speaker_id=speaker_id,
                char_start=char_start,
                char_end=char_end,
                form=form,
            )
        )
        cursor = m.end()
    parts.append(pattern[cursor:])
    text = "".join(parts)
    return text, items


def generate_dialogue(template: DialogueTemplate, index_in_split: int, seed: int) -> Dialogue:
    """템플릿 하나로 대화 하나를 만든다. 같은 (template, index, seed) → 같은 대화."""
    dialogue_id = f"{template.split}_{template.template_id}_{index_in_split:03d}"
    rng = random.Random(_stable_int(seed, template.template_id, index_in_split))
    speakers = _make_speakers(dialogue_id, template.split, index_in_split, rng)
    spk = {s.role: s for s in speakers}
    turns: list[Turn] = []
    gold: list[GoldItem] = []
    for ti, (role, pattern) in enumerate(template.turns):
        turn_id = f"{dialogue_id}_t{ti:02d}"
        text, items = _fill_turn(pattern, rng, template.profile, dialogue_id, turn_id, spk[role].speaker_id)
        turns.append(Turn(turn_id=turn_id, index=ti, speaker_id=spk[role].speaker_id, role=role, text=text))
        for it in items:
            it.item_id = f"{dialogue_id}_g{len(gold):02d}"
            gold.append(it)
    return Dialogue(
        dialogue_id=dialogue_id,
        template_id=template.template_id,
        consultation_type=template.consultation_type,
        split=template.split,
        seed=seed,
        speakers=speakers,
        turns=turns,
        gold=gold,
        fictional=True,
    )


def generate_split(split: str, n: int, seed: int) -> list[Dialogue]:
    """split 에 속한 템플릿을 돌아가며 n개의 대화를 생성한다."""
    ts = templates_for_split(split)
    out: list[Dialogue] = []
    for i in range(n):
        t = ts[i % len(ts)]
        out.append(generate_dialogue(t, i, seed))
    return out


def all_gold_turn_texts(dialogue: Dialogue) -> dict[str, str]:
    """turn_id → 대본 원문."""
    return {t.turn_id: t.text for t in dialogue.turns}


def non_target_text_of_turn(dialogue: Dialogue, turn: Turn) -> str:
    """한 turn 에서 비식별 대상 항목 표면을 뺀 비대상 정답 텍스트."""
    spans = sorted(
        [(g.char_start, g.char_end) for g in dialogue.gold if g.turn_id == turn.turn_id],
        reverse=True,
    )
    s = turn.text
    for cs, ce in spans:
        s = s[:cs] + s[ce:]
    return s
