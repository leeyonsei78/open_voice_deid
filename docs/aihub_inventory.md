# AI Hub 원본 데이터 인벤토리

## 범위와 방법

- 원본 루트: `C:\vm_originals\AI_Hub_data`
- 원본 폴더와 파일은 읽기 전용으로 스캔했으며, 복사·추출·수정하지 않았다.
- 파일 수·확장자·용량은 디스크에 존재하는 파일 기준이다. ZIP 내부 파일은 별도
  논리 파일 집계로 기록했으므로 두 수치를 합산하지 않는다.
- ZIP은 원본 위치에 풀지 않고 스트림으로 읽었다.
- 음성은 파일 헤더의 샘플레이트·채널·길이만 읽었고, JSON은 키 이름만 수집했다.
  대화 문장과 음성 내용은 이 문서에 기록하지 않았다.

## 폴더별 디스크 인벤토리

| 폴더 | 파일 수 | 총 용량 | 확장자별 파일 수 |
|---|---:|---:|---|
| `022.민원(콜센터) 질의-응답 데이터` | 78 | 14,971,949,937 B (14.972 GB) | `.irx450` 1, `.irx869` 1, `.txt` 3, `.zip` 73 |
| `25.금융분야 고객상담 데이터` | 12 | 319,957,349 B (0.320 GB) | `.zip` 12 |
| `3.개방데이터` | 2 | 38,947,792,911 B (38.948 GB) | `.zip` 2 |
| `상담 음성` | 1,648,650 | 2,574,226,705 B (2.574 GB) | `.irx355` 1, `.json` 49,839, `.txt` 1,598,800, `.zip` 10 |

## ZIP 내부 논리 파일

아래 수는 ZIP 디렉터리 엔트리 중 실제 파일만 센 것이다. 디렉터리 엔트리는
제외했으며, 압축 해제 기준 용량을 함께 적었다.

| 폴더 | ZIP 수 | 읽힌 파일 엔트리 수 | 압축 해제 기준 용량 | 내부 확장자별 파일 수 |
|---|---:|---:|---:|---|
| `022.민원(콜센터) 질의-응답 데이터` | 73 | 7,593 | 16,090,142,882 B (16.090 GB) | `.json` 39, `.m4a` 2,758, `.mp3` 4,796 |
| `25.금융분야 고객상담 데이터` | 12 | 155,262 | 832,929,949 B (0.833 GB) | `.json` 155,262 |
| `3.개방데이터` | 2 | 6,868 | 88,919,165,720 B (88.919 GB) | `.json` 3,434, `.wav` 3,434 |
| `상담 음성` | 10 | 1,648,639 | 514,794,530 B (0.515 GB) | `.json` 49,839, `.txt` 1,598,800 |

### 읽을 수 없는 ZIP

- `022.민원(콜센터) 질의-응답 데이터/01.데이터/1.Training/원천데이터_220125_add/쇼핑/배송.zip`
- `022.민원(콜센터) 질의-응답 데이터/01.데이터/1.Training/원천데이터_220125_add/쇼핑/업무처리.zip`
- `상담 음성/Training/[원천]KtelSpeech_train_D60_wav_0.zip`

위 3개는 `BadZipFile`로 열리지 않아 내부 파일 목록과 음성 헤더를 산출하지
못했다. 디스크 파일 수와 용량에는 포함되어 있다.

확장자가 `.irx`인 다음 파일도 ZIP 로컬 파일 시그니처 또는 빈 파일 형태였지만
정상 ZIP으로 열리지 않았다. 따라서 내부 파일·음성으로 중복 집계하지 않았다.

- `022.민원(콜센터) 질의-응답 데이터/01.데이터/1.Training/원천데이터_220125_add/쇼핑/배송.zip.irx869`
- `022.민원(콜센터) 질의-응답 데이터/01.데이터/1.Training/원천데이터_220125_add/쇼핑/업무처리.zip.irx450`
- `상담 음성/Training/[원천]KtelSpeech_train_D60_wav_0.zip.irx355`

## 음성 메타데이터

길이는 음성 헤더에서 읽은 전체 길이이며, `HH:MM:SS`는 반올림 표시다.

| 폴더 | 음성 파일 수·형식 | 샘플레이트 분포 | 채널 분포 | 총 길이 |
|---|---|---|---|---:|
| `022.민원(콜센터) 질의-응답 데이터` | 7,554 (M4A 2,758; MP3 4,796) | 32,000 Hz 638; 44,100 Hz 2,889; 48,000 Hz 4,027 | 1채널 2,758; 2채널 4,796 | 868,306.378초 (241.20시간; 10일 01:11:46) |
| `25.금융분야 고객상담 데이터` | 확인된 음성 없음 | - | - | 0초 |
| `3.개방데이터` | 3,434 (WAV) | 24,000 Hz 3,434 | 1채널 3,434 | 1,851,686.357초 (514.36시간; 21일 10:21:26) |
| `상담 음성` | 확인 가능한 음성 헤더 없음 | 측정 불가 | 측정 불가 | 측정 불가 |

`상담 음성`은 폴더명과 달리 이번 읽기에서 유효한 음성 파일을 확인하지
못했다. 음성 ZIP 후보와 `.irx355` 컨테이너가 유효한 ZIP으로 열리지 않으므로
해당 컨테이너 내부의 음성 존재 여부는 판정하지 않았다.

## 라벨 JSON 필드 구조

아래는 JSON 값이 아니라 관찰된 키 이름과 배열 구조만 적은 것이다.
읽을 수 있었던 JSON의 디코딩 오류는 없었으며, 집계 중 보고된 ZIP 오류는
앞서 열거한 손상·비표준 컨테이너에서 발생한 것이다.

### `022.민원(콜센터) 질의-응답 데이터`

ZIP 내부 JSON 39개. 최상위는 배열이며 관찰된 키는 다음과 같다.

`[].QA`, `[].개체명 `, `[].고객답변`, `[].고객의도`,
`[].고객질문(요청)`, `[].대화셋일련번호`, `[].도메인`, `[].문장번호`,
`[].상담사답변`, `[].상담사의도`, `[].상담사질문(요청)`, `[].용어사전`,
`[].지식베이스`, `[].카테고리`, `[].화자`

`[].개체명 `은 키 이름 끝에 공백이 있는 형태로 관찰되었다.

### `25.금융분야 고객상담 데이터`

ZIP 내부 JSON 155,262개. 관찰된 키 구조는 다음과 같다.

`consulting`, `consulting.consulting_category`,
`consulting.consulting_summary`, `consulting.consulting_topic`,
`qa_data`, `qa_data[].consulting_purpose`,
`qa_data[].consulting_situation`, `qa_data[].core_financial_terms`,
`qa_data[].input`, `qa_data[].input.answer`,
`qa_data[].input.follow_up_question`, `qa_data[].input.question`,
`qa_data[].input_length`, `qa_data[].instruction`, `qa_data[].output`,
`qa_data[].qa_id`, `qa_data[].qa_topic`, `qa_data[].task_category`,
`source`, `source.client_age`,
`source.client_gender`, `source.consulting_client`,
`source.consulting_client_type`, `source.consulting_content`,
`source.source_date`, `source.source_id`, `source.source_institution`,
`source.source_length`

### `3.개방데이터`

ZIP 내부 라벨 JSON 3,434개. 관찰된 키 구조는 다음과 같다.

`session_info`, `session_info.context_info`,
`session_info.original_spec`, `session_info.original_spec.bit_rate`,
`session_info.original_spec.sampling_rate`, `session_info.speaker_info`,
`session_info.speaker_info[].age`, `session_info.speaker_info[].gender`,
`session_info.speaker_info[].role`, `session_info.speaker_info[].speaker_id`,
`session_info.timestamps`, `session_info.timestamps[].content`,
`session_info.timestamps[].end`, `session_info.timestamps[].index`,
`session_info.timestamps[].speaker_id`, `session_info.timestamps[].start`

### `상담 음성`

디스크 JSON 49,839개와 ZIP 내부 JSON 49,839개에서 같은 구조를 확인했다.

`dataSet`, `dataSet.date`, `dataSet.dialogs`,
`dataSet.dialogs[].audioPath`, `dataSet.dialogs[].speaker`,
`dataSet.dialogs[].textPath`, `dataSet.typeInfo`,
`dataSet.typeInfo.category`, `dataSet.typeInfo.inputType`,
`dataSet.typeInfo.place`, `dataSet.typeInfo.speakers`,
`dataSet.typeInfo.speakers[].age`, `dataSet.typeInfo.speakers[].gender`,
`dataSet.typeInfo.speakers[].id`, `dataSet.typeInfo.speakers[].residence`,
`dataSet.typeInfo.speakers[].type`, `dataSet.typeInfo.subcategory`,
`dataSet.version`

## 라이선스·이용조건 파일

파일명과 ZIP 내부 엔트리명을 기준으로 `license`, `licence`, `terms`,
`agreement`, `이용약관` 등에 해당하는 별도 라이선스·이용조건 파일은
발견하지 못했다. 다음 3개 README는 존재하지만, 읽은 범위에서는 라이선스
조항이 아니라 학습/검증 데이터 구성과 대화 건수 목록을 설명하는 안내 파일이었다.

- `022.민원(콜센터) 질의-응답 데이터/01.데이터/1.Training/라벨링데이터_220125_add/쇼핑/readme_K쇼핑_Training.txt`
  — K쇼핑 학습 분류별 데이터 목록 안내
- `022.민원(콜센터) 질의-응답 데이터/01.데이터/1.Training/라벨링데이터_220125_add/질병관리본부/readme_질병관리본부_Training.txt`
  — 질병관리본부 학습 분류별 데이터 목록 안내
- `022.민원(콜센터) 질의-응답 데이터/01.데이터/2.Validation/라벨링데이터_220125_add/질병관리본부/readme_질병관리본부_Validation.txt`
  — 질병관리본부 검증 분류별 데이터 목록 안내

이 문서는 로컬 원본의 파일·컨테이너 메타데이터 인벤토리이며, 원본 데이터의
이용 허가나 법적 이용 가능성을 판단하는 문서가 아니다.
