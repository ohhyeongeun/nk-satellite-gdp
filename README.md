# Satellite-Based Estimation of North Korea's Real Economic Scale (위성영상 기반 북한의 실질 경제규모 추정)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-green.svg)](pyproject.toml)

**인지자원경제학(Cognitive Resource Economics)** 도전 과제 #2인 **위성영상(야간조도 NTL + 주간 지표) 기반 북한의 실질 경제규모 추정(`nk-satellite-gdp`)** 연구 저장소입니다. 야간조도(VIIRS NTL) 단독 추정 시 전력난으로 발생하는 **암흑 바닥 편의(Darkness-Floor Bias)**를 주간 시가지·시장 면적(`BuiltUp`), 농작물 식생지수(`NDVI`), 산업 열이상(`Thermal`) 융합 계량모형으로 보정하고, 북한 10개 시도(평양 + 9개 도)의 2012–2025년 실질 GDP를 추정합니다.

## 주요 검증 결과

### 1. 비교국 다중 위성지표 보정 (아시아 10개 비교국 × 2012–2025, $N = 140$)
- **NTL 단독 모형**: $R^2 = 0.9914$, 5-Fold CV Log-RMSE = `0.1121`
- **다중 융합 모형 (NTL + BuiltUp + NDVI + Thermal)**: $R^2 = 0.9991$, 5-Fold CV Log-RMSE = `0.0370` (**교차검증 오차 -67.0% 절감**)
- 구조 탄력성(HC1): $\hat{\psi}_{\text{NTL}} = 0.3038$, $\hat{\psi}_{\text{BuiltUp}} = 0.3819$, $\hat{\psi}_{\text{NDVI}} = 0.1177$, $\hat{\psi}_{\text{Thermal}} = 0.1986$

### 2. 2025년 북한 실질 GDP 및 암흑 바닥 편의 (Darkness Bias)
- **다중 융합 추정치**: **\$48.41B** (BOK형 벤치마크 \$51.91B에 근접)
- **NTL 단독 추정치**: **\$36.54B** (**전국 평균 -24.51% 과소추정**)
- **거시 충격 포착**: 유엔 대북제재(2016→2018) **-13.19%**, 코로나 국경봉쇄(2019→2021) **-2.78%**, 북중·북러 교역 반등(2022→2025) **+13.01%**
- **지역 격차 (2025년 시도별 지니계수 = `0.353`)**:
  - 평양: 전국 GDP의 **29.41%** (\$14.24B), 전력 우선 배분으로 암흑 편의 **-0.35%**
  - 양강도(**-46.58%**), 황해남도(**-42.70%**), 강원도(**-38.51%**), 자강도(**-38.48%**) 등 농촌·내륙 지역은 야간조도 단독 추정 시 극심한 과소추정 발생

## 재현 방법

```bash
pip install numpy pandas scipy matplotlib pytest
PYTHONPATH=. python3 src/gdp_estimator.py
PYTHONPATH=. python3 src/plot_figures.py
PYTHONPATH=. pytest -v
```
