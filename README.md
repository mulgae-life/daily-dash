# 데일리 데스크 (daily-dash)

매일 엄선한 AI 논문과 테크 화제 한국어 요약, 실시간 날씨·환율, 개인 업무 도구를 한 화면에 통합한 정적 웹 대시보드입니다.

- **라이브 URL**: https://mulgae-life.github.io/daily-dash/

## 주요 기능

- **매일 자동 한국어 브리핑**: 매일 오전 07:00 KST에 GitHub Actions가 Hugging Face Daily Papers 상위 논문(2~3편, 5줄 핵심 요약)과 Hacker News 주요 테크 화제(5편, 2~3줄 핵심 요약)를 Gemma 4로 요약해 `data/daily.json`에 반영합니다.
- **실시간 브리핑 마스트헤드**: KST 시계, 시간대별 인사말, 서울 날씨, USD/KRW 환율 요약, 09:00–18:00 근무 진행 필라멘트 제공
- **개인 데스크**: 오늘의 핵심 목표 3건, 미완료 우선 체크리스트(삭제·완료 정리 5초 실행 취소 지원), 14영업일 환율 인터랙티브 차트, 자동 저장 빠른 메모
- **AI·테크 레이더**: 한국어 5줄 논문 요약, 한국어 테크 화제 요약, 원문·arXiv·HN 토론 링크, 인기순·기본순 정렬, 키워드·검색 필터, 북마크, `+메모` 빠른 추가, 원클릭 마크다운 브리핑 복사
- **상태 유지 및 안정성**: 페이지 로드 시 날씨·환율·데일리 브리핑 자동 갱신, 브라우저 캐시(`localStorage`), 자정(KST) 날짜 롤오버, 다중 탭 동기화, URL 필터 동기화, 키보드 단축키(`/`, `1`–`4`, `s`, `r`, `d`, `Esc`, `?`)

## 아키텍처 및 데이터 흐름

| 항목 | 수집·갱신 방식 | 출처 / 모델 |
|---|---|---|
| 서울 날씨 | 브라우저 실시간 조회 (CORS) | [Open-Meteo](https://open-meteo.com/) |
| 환율 (USD·EUR·JPY) | 브라우저 실시간 조회 (CORS) | [Frankfurter](https://frankfurter.dev/) |
| AI 논문 요약 (3편) | GitHub Actions 일간 배치 (`data/daily.json`) | [Hugging Face Daily Papers](https://huggingface.co/papers) + Gemma 4 (`gemma-4-31b-it`, 폴백 `gemma-4-26b-a4b-it`) |
| 테크 화제 요약 (5편) | GitHub Actions 일간 배치 (`data/daily.json`) | [Hacker News API](https://github.com/HackerNews/API) + Gemma 4 |

## 자동 브리핑 설정 (최초 1회)

이 저장소의 [`.github/workflows/daily-briefing.yml`](.github/workflows/daily-briefing.yml) 워크플로우가 매일 한국 시간 오전 7시에 자동 실행되려면 Gemini API 키 등록이 필요합니다.

1. **API 키 발급**: [Google AI Studio API Keys](https://aistudio.google.com/apikey)에서 무료 등급 API 키를 생성합니다.
2. **GitHub 시크릿 등록**: 저장소의 **Settings → Secrets and variables → Actions → New repository secret**에서 이름 `GEMINI_API_KEY`로 키를 저장합니다.
3. **수동 테스트 실행**: 저장소 **Actions → Daily Korean Briefing → Run workflow**를 눌러 `data/daily.json` 자동 커밋 및 Pages 반영을 확인합니다.

## 로컬 수동 실행 및 검증

```bash
# 스키마 검증만 실행
python3 scripts/generate_daily.py --validate-only --output data/daily.json

# API 키로 한국어 브리핑 수동 생성
GEMINI_API_KEY="your-key" python3 scripts/generate_daily.py --output data/daily.json
```

## 개인 데이터 보관

핵심 목표, 체크리스트, 빠른 메모, 북마크, 테마 설정, 최근 캐시는 사용자의 브라우저 `localStorage`(`daily-desk-v1:*`)에만 저장되며 외부 서버로 전송되지 않습니다.
