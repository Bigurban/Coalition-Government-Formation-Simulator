import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import itertools
import numpy as np
import math


# ==========================================
# --- 1. 데이터 정제 ---
# ==========================================
EXPECTED_COLUMNS = [
    '정당명',
    '정당 상태',
    '이전 득표율(%)',
    '득표율(%)',
    '이전 1차 득표율(%)',
    '이전 2차 득표율(%)',
    '1차 득표율(%)',
    '2차 득표율(%)',
    '지역구의석',
    '1차 당선의석',
    '2차 당선의석',
    '비례지역구 의석(직접)',
    '비례전국구 의석(직접)',
    '이념위치(1-10)',
]

FLOAT_VOTE_COLS = [
    '이전 득표율(%)',
    '득표율(%)',
    '이전 1차 득표율(%)',
    '이전 2차 득표율(%)',
    '1차 득표율(%)',
    '2차 득표율(%)',
]

INT_SEAT_COLS = [
    '지역구의석',
    '1차 당선의석',
    '2차 당선의석',
    '비례지역구 의석(직접)',
    '비례전국구 의석(직접)',
]

# 1990~2010년 헝가리 20개 주(부다페스트 포함) 비례지역구 의석 정수 (총합 152석)
HUNGARY_20_REGIONS_152 = [
    28, 14, 11, 9, 8, 8, 7, 6, 6, 6,
    6, 6, 5, 5, 5, 5, 5, 4, 4, 4,
]


def clean_input_df(df):
    df_clean = df.copy()
    if df_clean.empty:
        return pd.DataFrame(columns=EXPECTED_COLUMNS)

    if '정당명' not in df_clean.columns:
        df_clean['정당명'] = '무명정당'
    df_clean['정당명'] = df_clean['정당명'].fillna('무명정당').astype(str)

    if '정당 상태' not in df_clean.columns:
        df_clean['정당 상태'] = '기성'
    df_clean['정당 상태'] = df_clean['정당 상태'].fillna('기성').astype(str)

    for col in FLOAT_VOTE_COLS:
        if col not in df_clean.columns:
            df_clean[col] = 0.0
        df_clean[col] = (
            pd.to_numeric(df_clean[col], errors='coerce')
            .fillna(0.0)
            .astype(float)
            .clip(0.0, 100.0)
        )

    for col in INT_SEAT_COLS:
        if col not in df_clean.columns:
            df_clean[col] = 0
        df_clean[col] = (
            pd.to_numeric(df_clean[col], errors='coerce')
            .fillna(0)
            .astype(int)
            .clip(lower=0)
        )

    if '이념위치(1-10)' not in df_clean.columns:
        df_clean['이념위치(1-10)'] = 5.0
    df_clean['이념위치(1-10)'] = (
        pd.to_numeric(df_clean['이념위치(1-10)'], errors='coerce')
        .fillna(5.0)
        .astype(float)
        .clip(1.0, 10.0)
    )

    extra_cols = [c for c in df_clean.columns if c not in EXPECTED_COLUMNS]
    return df_clean[EXPECTED_COLUMNS + extra_cols]


# ==========================================
# --- 2. 비례대표 의석 배분 공식 ---
# ==========================================
def allocate_pr_seats(votes, num_seats, method):
    seats = pd.Series(0, index=votes.index, dtype=int)
    if num_seats <= 0 or votes.sum() <= 0:
        return seats

    if method == "최대잔여법 (헤어 쿼터)":
        quota = votes.sum() / num_seats
        seats = np.floor(votes / quota).astype(int)
        rem_seats = int(num_seats - seats.sum())
        if rem_seats > 0:
            remainders = (votes / quota) - seats
            for idx in remainders.nlargest(rem_seats).index:
                seats[idx] += 1
    else:
        for _ in range(int(num_seats)):
            if method == "최고평균법 (동트)":
                quotients = votes / (seats + 1)
            else:
                quotients = votes / (2 * seats + 1)
            max_idx = quotients.idxmax()
            seats[max_idx] += 1
    return seats


def _scale_regional_magnitudes(target_max_seats, base_magnitudes=None):
    """비례지역구 최대 의석수가 152석에서 변경될 경우 20개 주 의석 분포를 비례 조정."""
    if base_magnitudes is None:
        base_magnitudes = HUNGARY_20_REGIONS_152
    target_max_seats = int(target_max_seats)
    if target_max_seats <= 0:
        return []
    if target_max_seats == sum(base_magnitudes):
        return list(base_magnitudes)

    base_series = pd.Series(base_magnitudes, dtype=float)
    scaled = allocate_pr_seats(base_series, target_max_seats, "최대잔여법 (헤어 쿼터)")
    return [int(x) for x in scaled.tolist() if int(x) > 0]


# ==========================================
# --- 3. 선거제도 연산 모듈 ---
# ==========================================
def calc_pure_pr(df, total_seats, threshold, pr_method, premium_percent=0):
    df_res = clean_input_df(df)
    df_res['최종의석'] = 0
    if df_res.empty:
        return df_res

    premium_seats = int(total_seats * (premium_percent / 100.0))
    rem_seats = int(total_seats) - premium_seats

    df_valid = df_res[df_res['득표율(%)'] >= threshold].copy()
    if df_valid.empty or df_valid['득표율(%)'].sum() <= 0:
        return df_res

    if premium_seats > 0:
        winner_idx = df_valid['득표율(%)'].idxmax()
        df_valid.loc[winner_idx, '최종의석'] += premium_seats

    df_valid['비례의석'] = allocate_pr_seats(df_valid['득표율(%)'], rem_seats, pr_method)
    df_valid['최종의석'] += df_valid['비례의석']
    df_res.update(df_valid[['최종의석']])
    df_res['최종의석'] = df_res['최종의석'].astype(int)
    return df_res


def calc_parallel(df, pr_seats, threshold, pr_method):
    df_res = clean_input_df(df)
    df_res['비례의석'] = 0
    df_res['최종의석'] = df_res['지역구의석'].copy()
    if df_res.empty:
        return df_res

    df_pr_valid = df_res[df_res['득표율(%)'] >= threshold].copy()
    if not df_pr_valid.empty and df_pr_valid['득표율(%)'].sum() > 0:
        df_pr_valid['비례의석'] = allocate_pr_seats(df_pr_valid['득표율(%)'], pr_seats, pr_method)
        df_res.update(df_pr_valid[['비례의석']])

    df_res['최종의석'] = df_res['지역구의석'] + df_res['비례의석'].astype(int)
    return df_res


def calc_mmp(df, total_target_seats, threshold, pr_method, allow_overhang=True):
    df_res = clean_input_df(df)
    df_res['비례의석'] = 0
    df_res['최종의석'] = df_res['지역구의석'].copy()
    if df_res.empty:
        return df_res

    df_pr_valid = df_res[df_res['득표율(%)'] >= threshold].copy()
    if not df_pr_valid.empty and df_pr_valid['득표율(%)'].sum() > 0:
        df_pr_valid['목표의석'] = allocate_pr_seats(df_pr_valid['득표율(%)'], total_target_seats, pr_method)
        df_pr_valid['비례의석'] = (df_pr_valid['목표의석'] - df_pr_valid['지역구의석']).clip(lower=0)
        df_res.update(df_pr_valid[['비례의석']])

    if not allow_overhang:
        current_total = df_res['지역구의석'].sum() + df_res['비례의석'].sum()
        if current_total > total_target_seats:
            available_pr = int(total_target_seats - df_res['지역구의석'].sum())
            if available_pr <= 0:
                df_res['비례의석'] = 0
            else:
                total_planned = df_res['비례의석'].sum()
                if total_planned > 0:
                    df_res['비례의석'] = allocate_pr_seats(df_res['비례의석'], available_pr, pr_method)

    df_res['최종의석'] = df_res['지역구의석'] + df_res['비례의석'].fillna(0).astype(int)
    return df_res


def calc_stv_proxy(df, total_seats):
    df_res = clean_input_df(df)
    df_res['최종의석'] = 0
    if df_res.empty or total_seats <= 0:
        return df_res

    df_sim = df_res.copy()
    df_sim['현재득표'] = df_sim['득표율(%)'].copy()
    quota = 100.0 / (total_seats + 1)
    seats_allocated = 0
    loop_guard = 0

    while seats_allocated < total_seats and len(df_sim[df_sim['현재득표'] > 0]) > 0 and loop_guard < 1000:
        loop_guard += 1
        for idx, row in df_sim.iterrows():
            if row['현재득표'] >= quota and seats_allocated < total_seats:
                df_sim.loc[idx, '최종의석'] += 1
                df_sim.loc[idx, '현재득표'] -= quota
                seats_allocated += 1

        if all(df_sim['현재득표'] < quota) and seats_allocated < total_seats:
            active_parties = df_sim[df_sim['현재득표'] > 0]
            if active_parties.empty:
                break
            loser_idx = active_parties['현재득표'].idxmin()
            transfer_votes = df_sim.loc[loser_idx, '현재득표']
            df_sim.loc[loser_idx, '현재득표'] = 0.0

            active_others = df_sim[df_sim['현재득표'] > 0]
            if not active_others.empty:
                loser_ideology = df_sim.loc[loser_idx, '이념위치(1-10)']
                distances = (active_others['이념위치(1-10)'] - loser_ideology).abs()
                closest_idx = distances.idxmin()
                df_sim.loc[closest_idx, '현재득표'] += transfer_votes
            else:
                break

    df_res['최종의석'] = df_sim['최종의석'].astype(int)
    return df_res


def calc_fptp_direct(df):
    """소선거구제(단순다수제): 입력한 지역구의석을 최종의석으로 직접 반영."""
    df_res = clean_input_df(df)
    df_res['최종의석'] = df_res['지역구의석'].astype(int)
    return df_res


def calc_two_round_direct(df):
    """결선투표제: 1차 당선의석 + 2차 당선의석을 최종의석으로 직접 반영."""
    df_res = clean_input_df(df)
    df_res['최종의석'] = (df_res['1차 당선의석'] + df_res['2차 당선의석']).astype(int)
    return df_res


def calc_hungary_3tier(
    df,
    smd_target_seats=176,
    regional_max_seats=152,
    national_min_seats=58,
    threshold=5.0,
    use_direct_tier23=False,
    comp_method="최고평균법 (동트)",
):
    """
    1990~2010년 헝가리 3층 혼합형 선거제도 (Supermixed 3-Tier System)
    - 제1층: 결선투표제 소선거구 (기본 176석) -> '1차 당선의석' + '2차 당선의석' 직접 반영
    - 제2층: 주(지역)별 폐쇄명부 비례지역구 (최대 152석)
        * 자동 연산 시: 20개 주 의석 분포 + 하겐바흐-비쇼프 쿼터(V / (M+1)) + 2/3 쿼터 잔여 규정
        * 2/3 쿼터에 미달하여 배분되지 못한 의석은 자동으로 제3층 비례전국구로 이월
    - 제3층: 보정용 폐쇄명부 비례전국구 (최소 58석 + 제2층 미배분 이월 의석)
        * 자동 연산 시: [제1층 소선거구 낙선 사표] + [제2층 비례지역구 미사용 잔여표(2/3 잔여 의석 획득 시 부족분 차감)] 합산 후 동트 방식 배분
    """
    df_res = clean_input_df(df)
    df_res['소선거구 의석'] = (df_res['1차 당선의석'] + df_res['2차 당선의석']).astype(int)
    df_res['비례지역구 의석'] = 0
    df_res['비례전국구 의석'] = 0
    df_res['보정용 파편표(추정)'] = 0.0
    df_res['최종의석'] = 0

    meta = {
        'smd_seats': int(df_res['소선거구 의석'].sum()),
        'regional_seats_allocated': 0,
        'rolled_over_seats': 0,
        'national_seats_allocated': 0,
        'mode': '직접 입력' if use_direct_tier23 else '자동 3층 연산',
    }

    if df_res.empty:
        return df_res, meta

    if use_direct_tier23:
        df_res['비례지역구 의석'] = df_res['비례지역구 의석(직접)'].astype(int)
        df_res['비례전국구 의석'] = df_res['비례전국구 의석(직접)'].astype(int)
        df_res['최종의석'] = (
            df_res['소선거구 의석']
            + df_res['비례지역구 의석']
            + df_res['비례전국구 의석']
        ).astype(int)

        alloc_reg = int(df_res['비례지역구 의석'].sum())
        alloc_nat = int(df_res['비례전국구 의석'].sum())
        meta['regional_seats_allocated'] = alloc_reg
        meta['rolled_over_seats'] = max(0, int(regional_max_seats) - alloc_reg)
        meta['national_seats_allocated'] = alloc_nat
        return df_res, meta

    # --- 자동 3층 연산 모드 ---
    eligible_mask = df_res['득표율(%)'] >= threshold
    eligible_indices = df_res[eligible_mask].index.tolist()
    total_list_votes_all = float(df_res['득표율(%)'].sum())

    regional_seats = pd.Series(0, index=df_res.index, dtype=int)
    regional_fragment_votes = pd.Series(0.0, index=df_res.index, dtype=float)
    unallocated_regional = 0

    region_magnitudes = _scale_regional_magnitudes(regional_max_seats)
    total_mag = sum(region_magnitudes)

    # 제2층: 20개 주별 하겐바흐-비쇼프 쿼터 + 2/3 잔여 규정 시뮬레이션
    if eligible_indices and total_list_votes_all > 0 and total_mag > 0:
        for mag in region_magnitudes:
            # 해당 주의 투표 비중 = mag / total_mag
            region_weight = mag / float(total_mag)
            region_total_votes = total_list_votes_all * region_weight
            quota = region_total_votes / float(mag + 1)
            if quota <= 0:
                unallocated_regional += mag
                continue

            party_reg_votes = df_res.loc[eligible_indices, '득표율(%)'] * region_weight
            full_seats = np.floor(party_reg_votes / quota).astype(int)
            remainders = party_reg_votes - (full_seats * quota)

            seats_left = mag - int(full_seats.sum())
            rem_seats_won = pd.Series(0, index=eligible_indices, dtype=int)

            # 2/3 쿼터 이상인 잔여표에 한해 잔여 의석 배분
            if seats_left > 0:
                qualifying = remainders[remainders >= (2.0 / 3.0) * quota].sort_values(ascending=False)
                for idx in qualifying.index[:seats_left]:
                    rem_seats_won[idx] += 1

            total_reg_won = full_seats + rem_seats_won
            allocated_here = int(total_reg_won.sum())
            unallocated_regional += max(0, mag - allocated_here)

            for idx in eligible_indices:
                regional_seats[idx] += int(total_reg_won[idx])
                if rem_seats_won[idx] > 0:
                    # 헝가리 선거법: 2/3~1 쿼터 미만으로 의석을 얻은 경우 부족분(Q - r)을 보정표에서 차감
                    deficit = quota - remainders[idx]
                    regional_fragment_votes[idx] -= float(deficit)
                else:
                    # 의석 획득에 쓰이지 않은 잔여표는 보정용 전국구로 이월
                    regional_fragment_votes[idx] += float(remainders[idx])
    else:
        unallocated_regional = int(regional_max_seats)

    df_res['비례지역구 의석'] = regional_seats.astype(int)

    # 제1층: 소선거구 낙선 사표(1차 득표율 기준, 미입력 시 정당명부 득표율 대체)
    use_smd_1st = float(df_res['1차 득표율(%)'].sum()) > 0
    smd_vote_col = '1차 득표율(%)' if use_smd_1st else '득표율(%)'
    actual_smd_total = max(int(df_res['소선거구 의석'].sum()), int(smd_target_seats), 1)

    smd_fragment_votes = pd.Series(0.0, index=df_res.index, dtype=float)
    for idx in eligible_indices:
        v_smd = float(df_res.loc[idx, smd_vote_col])
        won_ratio = min(1.0, float(df_res.loc[idx, '소선거구 의석']) / float(actual_smd_total))
        # 당선 지역구에서는 1위 후보 표가 소모되고, 낙선 지역구 표만 전국구 보정표로 이월
        smd_fragment_votes[idx] = v_smd * (1.0 - won_ratio)

    # 제3층: 보정용 비례전국구 (최소 58석 + 제2층 미배분 이월 의석)
    total_national_pool = int(national_min_seats) + int(unallocated_regional)
    total_fragment_votes = (smd_fragment_votes + regional_fragment_votes).clip(lower=0.0)
    df_res['보정용 파편표(추정)'] = total_fragment_votes.round(2)

    if eligible_indices and total_national_pool > 0:
        elig_frag = total_fragment_votes.loc[eligible_indices]
        if float(elig_frag.sum()) <= 0:
            # 파편표가 모두 0인 극단적 경우 봉쇄조항 통과 정당명부 득표율로 대체
            elig_frag = df_res.loc[eligible_indices, '득표율(%)']
        nat_seats = allocate_pr_seats(elig_frag, total_national_pool, comp_method)
        df_res.loc[eligible_indices, '비례전국구 의석'] = nat_seats.astype(int)

    df_res['최종의석'] = (
        df_res['소선거구 의석']
        + df_res['비례지역구 의석']
        + df_res['비례전국구 의석']
    ).astype(int)

    meta['regional_seats_allocated'] = int(df_res['비례지역구 의석'].sum())
    meta['rolled_over_seats'] = int(unallocated_regional)
    meta['national_seats_allocated'] = int(df_res['비례전국구 의석'].sum())
    return df_res, meta


def get_metric_vote_columns(election_system, df):
    """선거제도 특성에 맞춰 갤러거 인덱스·변동성 계산에 사용할 득표율 열 결정."""
    if election_system == "결선투표제 (1·2차 의석 직접 반영)":
        if float(df['1차 득표율(%)'].sum()) > 0:
            return '1차 득표율(%)', '이전 1차 득표율(%)'
    return '득표율(%)', '이전 득표율(%)'


# ==========================================
# --- 4. 정치학 지표 연산 모듈 ---
# ==========================================
def calculate_gallagher_index(df, total_seats_actual, vote_col='득표율(%)'):
    if df.empty or total_seats_actual <= 0:
        return 0.0
    seat_share = (df['최종의석'] / total_seats_actual) * 100.0
    vote_share = df[vote_col]
    return round(float(np.sqrt(0.5 * ((vote_share - seat_share) ** 2).sum())), 2)


def calculate_enp(df, total_seats_actual):
    if df.empty or total_seats_actual <= 0:
        return 0.0
    seat_shares = df['최종의석'] / total_seats_actual
    sum_sq = float((seat_shares ** 2).sum())
    if sum_sq == 0:
        return 0.0
    return round(1.0 / sum_sq, 2)


def classify_party_system_jung(df, total_seats_actual):
    if df.empty or total_seats_actual <= 0:
        return "판별 불가"
    seats = df[df['최종의석'] > 0]['최종의석'].sort_values(ascending=False).tolist()
    n = len(seats)
    if n == 0:
        return "판별 불가"
    s_total = total_seats_actual
    s1 = seats[0]
    s2 = seats[1] if n > 1 else 0
    s3 = seats[2] if n > 2 else 0
    r1 = s1 / s_total
    rem1 = s_total - s1
    majority_req = (s_total // 2) + 1

    if r1 >= (2 / 3):
        return "일당지배제"
    if s1 >= majority_req:
        if s2 < (2 / 3) * rem1:
            return "일당우위제"
        return "양당제"
    else:
        if s2 >= (2 / 3) * rem1:
            return "양당 중심제"
        if n >= 3:
            if (s2 + s3) > s1 and (s2 + s3) >= majority_req and s2 < 2 * s3:
                return "삼당제"
        if n >= 4:
            return "다당제"
        return "다당제 (기타)"


def calculate_powell_tucker_volatility(df, vote_col='득표율(%)', prev_vote_col='이전 득표율(%)'):
    if df.empty:
        return 0.0, 0.0, 0.0
    df_calc = df.copy()
    df_calc['절대변동'] = (df_calc[vote_col] - df_calc[prev_vote_col]).abs()
    type_a_mask = df_calc['정당 상태'].isin(['신설/분열', '소멸'])
    type_b_mask = df_calc['정당 상태'] == '기성'
    type_a_vol = float(df_calc.loc[type_a_mask, '절대변동'].sum()) / 2.0
    type_b_vol = float(df_calc.loc[type_b_mask, '절대변동'].sum()) / 2.0
    total_vol = type_a_vol + type_b_vol
    return round(total_vol, 2), round(type_a_vol, 2), round(type_b_vol, 2)


def calculate_banzhaf_index(df, total_seats_actual):
    df_active = df[df['최종의석'].fillna(0) > 0].copy()
    party_names = df_active['정당명'].tolist()
    seats_dict = dict(zip(df_active['정당명'], df_active['최종의석']))
    majority = (total_seats_actual // 2) + 1
    critical_counts = {p: 0 for p in party_names}
    for r in range(1, len(party_names) + 1):
        for combo in itertools.combinations(party_names, r):
            combo_seats = sum(seats_dict[p] for p in combo)
            if combo_seats >= majority:
                for p in combo:
                    if combo_seats - seats_dict[p] < majority:
                        critical_counts[p] += 1
    total_criticals = sum(critical_counts.values())
    if total_criticals == 0:
        return {p: 0.0 for p in party_names}
    return {p: round((critical_counts[p] / total_criticals) * 100, 1) for p in party_names}


def calculate_shapley_shubik_index(df, total_seats_actual):
    df_active = df[df['최종의석'].fillna(0) > 0].copy()
    party_names = df_active['정당명'].tolist()
    seats_dict = dict(zip(df_active['정당명'], df_active['최종의석']))
    n = len(party_names)
    majority = (total_seats_actual // 2) + 1
    shapley_scores = {p: 0.0 for p in party_names}
    if n == 0:
        return shapley_scores
    for r in range(1, n + 1):
        for combo in itertools.combinations(party_names, r):
            combo_seats = sum(seats_dict[p] for p in combo)
            if combo_seats >= majority:
                for p in combo:
                    if combo_seats - seats_dict[p] < majority:
                        weight = (math.factorial(r - 1) * math.factorial(n - r)) / math.factorial(n)
                        shapley_scores[p] += weight
    return {p: round(score * 100, 1) for p, score in shapley_scores.items()}


# ==========================================
# --- 5. 연립정부 시나리오 탐색 ---
# ==========================================
def simulate_coalitions(df_valid, total_parliament_seats, shapley_dict):
    if total_parliament_seats <= 0:
        return []
    majority_threshold = (total_parliament_seats // 2) + 1
    valid_coalitions = []
    df_active = df_valid[df_valid['최종의석'].fillna(0) > 0]
    party_names = df_active['정당명'].dropna().unique().tolist()
    if len(party_names) < 2:
        return []
    r_max = min(len(party_names) + 1, 6)
    for r in range(2, r_max):
        for combo in itertools.combinations(party_names, r):
            combo_df = df_active[df_active['정당명'].isin(combo)]
            seats = int(combo_df['최종의석'].sum())
            if seats >= majority_threshold:
                min_ide = combo_df['이념위치(1-10)'].min()
                max_ide = combo_df['이념위치(1-10)'].max()
                ideological_spread = float(max_ide - min_ide)
                weighted_ideology = float((combo_df['이념위치(1-10)'] * combo_df['최종의석']).sum()) / seats
                combo_power = {p: shapley_dict.get(p, 0.0) for p in combo}
                formateur = max(combo_power, key=combo_power.get)
                gamson_allocation = {}
                for p in combo:
                    p_seats = int(df_active.loc[df_active['정당명'] == p, '최종의석'].values[0])
                    share = (p_seats / seats) * 100.0
                    gamson_allocation[p] = round(share, 1)
                valid_coalitions.append({
                    'coalition': combo,
                    'total_seats': seats,
                    'ideological_spread': round(ideological_spread, 2),
                    'weighted_ideology': round(weighted_ideology, 2),
                    'formateur': formateur,
                    'gamson': gamson_allocation,
                })
    return sorted(valid_coalitions, key=lambda x: (x['ideological_spread'], x['total_seats']))


# ==========================================
# --- 6. 의회 다이어그램 (아치 점 기반 / 웨스트민스터 사각형 기반) ---
# ==========================================
def get_ideology_color(ideology):
    try:
        normalized = (float(ideology) - 1.0) / 9.0
        normalized = max(0.0, min(1.0, normalized))
        r = int(255 * (1.0 - normalized))
        b = int(255 * normalized)
        g = int(190 * (1.0 - abs(normalized - 0.5) * 2.0))
        return f'rgb({r},{g},{b})'
    except Exception:
        return 'rgb(128,128,128)'


def _generate_arch_coordinates(total_seats):
    """더미 데이터 없이 수학적 동심 반원 좌표 생성 (좌파 -> 우파 각도 순 정렬)."""
    if total_seats <= 0:
        return []

    if total_seats <= 30:
        num_rows = 3
    elif total_seats <= 120:
        num_rows = 5
    elif total_seats <= 250:
        num_rows = 7
    elif total_seats <= 450:
        num_rows = 9
    elif total_seats <= 700:
        num_rows = 11
    else:
        num_rows = 13

    inner_r = 1.2
    outer_r = 3.2
    radii = np.linspace(inner_r, outer_r, num_rows)
    row_weights = radii / radii.sum()
    row_counts = np.floor(row_weights * total_seats).astype(int)
    row_counts = np.maximum(row_counts, 1)

    diff = total_seats - int(row_counts.sum())
    idx = num_rows - 1
    while diff > 0:
        row_counts[idx] += 1
        diff -= 1
        idx = (idx - 1) % num_rows
    idx = 0
    while diff < 0:
        if row_counts[idx] > 1:
            row_counts[idx] -= 1
            diff += 1
        idx = (idx + 1) % num_rows

    coords = []
    for r, count in zip(radii, row_counts):
        if count == 1:
            angles = [math.pi / 2.0]
        else:
            angles = np.linspace(math.pi, 0.0, int(count))
        for theta in angles:
            x = float(r * math.cos(theta))
            y = float(r * math.sin(theta))
            coords.append((theta, r, x, y))

    # 왼쪽(pi)에서 오른쪽(0) 순으로 정렬 (같은 각도면 안쪽 줄부터)
    coords.sort(key=lambda c: (-round(c[0], 6), c[1]))
    return [(x, y) for (_, _, x, y) in coords]


def _generate_westminster_coordinates(total_seats):
    """영국 웨스트민스터 양면 대좌(상단/하단 벤치 + 중앙 통로) 사각형 블록 좌표 생성."""
    if total_seats <= 0:
        return []

    top_count = math.ceil(total_seats / 2)
    bottom_count = total_seats - top_count

    if total_seats <= 40:
        rows_per_side = 2
    elif total_seats <= 120:
        rows_per_side = 4
    elif total_seats <= 280:
        rows_per_side = 5
    elif total_seats <= 500:
        rows_per_side = 6
    else:
        rows_per_side = 8

    cols_top = max(1, math.ceil(top_count / rows_per_side))
    cols_bot = max(1, math.ceil(bottom_count / rows_per_side))
    aisle_gap = 1.4

    coords = []
    # 상단 벤치 (좌측 -> 우측, 중앙 통로 가까운 줄부터 바깥쪽으로 채움)
    placed_top = 0
    for c in range(cols_top):
        for r in range(rows_per_side):
            if placed_top >= top_count:
                break
            coords.append((float(c), aisle_gap + float(r)))
            placed_top += 1

    # 하단 벤치 (좌측 -> 우측, 중앙 통로 가까운 줄부터 바깥쪽으로 채움)
    placed_bot = 0
    for c in range(cols_bot):
        for r in range(rows_per_side):
            if placed_bot >= bottom_count:
                break
            coords.append((float(c), -aisle_gap - float(r)))
            placed_bot += 1

    return coords


def draw_parliament_chart(df, style="유럽 대륙식 아치 (점 기반)"):
    df_valid = df[df['최종의석'].fillna(0) > 0].copy()
    if df_valid.empty:
        return go.Figure()

    df_sorted = df_valid.sort_values('이념위치(1-10)').reset_index(drop=True)
    total_seats = int(df_sorted['최종의석'].sum())
    if total_seats <= 0:
        return go.Figure()

    is_westminster = (style == "영국식 웨스트민스터 (사각형 기반)")
    coords = (
        _generate_westminster_coordinates(total_seats)
        if is_westminster
        else _generate_arch_coordinates(total_seats)
    )

    if total_seats <= 80:
        marker_size = 13
    elif total_seats <= 200:
        marker_size = 9.5
    elif total_seats <= 400:
        marker_size = 7.5
    elif total_seats <= 650:
        marker_size = 6.0
    else:
        marker_size = 4.8

    symbol = 'square' if is_westminster else 'circle'
    fig = go.Figure()

    seat_cursor = 0
    for _, row in df_sorted.iterrows():
        p_seats = int(row['최종의석'])
        p_name = str(row['정당명'])
        p_ideology = float(row['이념위치(1-10)'])
        p_color = get_ideology_color(p_ideology)

        p_coords = coords[seat_cursor:seat_cursor + p_seats]
        seat_cursor += p_seats
        xs = [c[0] for c in p_coords]
        ys = [c[1] for c in p_coords]

        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode='markers',
                name=f"{p_name} ({p_seats}석)",
                marker=dict(
                    symbol=symbol,
                    size=marker_size,
                    color=p_color,
                    line=dict(color='white', width=0.6),
                ),
                hovertemplate=(
                    f"<b>{p_name}</b><br>"
                    f"확보 의석: {p_seats}석 ({round(p_seats / total_seats * 100, 1)}%)<br>"
                    f"이념 위치: {p_ideology:.1f}<extra></extra>"
                ),
            )
        )

    if is_westminster:
        max_x = max((c[0] for c in coords), default=10.0)
        fig.add_shape(
            type="line",
            x0=-0.6,
            y0=0.0,
            x1=max_x + 0.6,
            y1=0.0,
            line=dict(color="rgba(150, 150, 150, 0.45)", width=2, dash="dot"),
        )
        fig.add_annotation(
            x=max_x / 2.0,
            y=0.0,
            text=f"중앙 통로 · 총 {total_seats}석",
            showarrow=False,
            font=dict(size=11, color="gray"),
            bgcolor="rgba(255,255,255,0.75)",
        )
    else:
        fig.add_annotation(
            x=0.0,
            y=0.35,
            text=f"<b>{total_seats}석</b><br><span style='font-size:11px'>과반 {(total_seats // 2) + 1}석</span>",
            showarrow=False,
            font=dict(size=16),
        )

    fig.update_layout(
        title=dict(text=f"최종 의회 구성 - {style} (총 {total_seats}석)", x=0.5),
        xaxis=dict(visible=False, scaleanchor="y", scaleratio=1),
        yaxis=dict(visible=False),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="top", y=-0.05, xanchor="center", x=0.5),
        margin=dict(t=45, b=40, l=10, r=10),
        height=430,
    )
    return fig


# ==========================================
# --- 7. 프리셋 데이터 생성 ---
# ==========================================
def get_default_party_data():
    return clean_input_df(pd.DataFrame([
        {
            '정당명': '정당 A', '정당 상태': '기성',
            '이전 득표율(%)': 30.0, '득표율(%)': 35.0,
            '이전 1차 득표율(%)': 29.0, '이전 2차 득표율(%)': 42.0,
            '1차 득표율(%)': 34.0, '2차 득표율(%)': 48.0,
            '지역구의석': 90, '1차 당선의석': 25, '2차 당선의석': 65,
            '비례지역구 의석(직접)': 54, '비례전국구 의석(직접)': 12,
            '이념위치(1-10)': 3.0,
        },
        {
            '정당명': '정당 B', '정당 상태': '기성',
            '이전 득표율(%)': 35.0, '득표율(%)': 28.0,
            '이전 1차 득표율(%)': 34.0, '이전 2차 득표율(%)': 45.0,
            '1차 득표율(%)': 27.5, '2차 득표율(%)': 38.0,
            '지역구의석': 85, '1차 당선의석': 18, '2차 당선의석': 48,
            '비례지역구 의석(직접)': 45, '비례전국구 의석(직접)': 16,
            '이념위치(1-10)': 7.0,
        },
        {
            '정당명': '정당 C', '정당 상태': '기성',
            '이전 득표율(%)': 20.0, '득표율(%)': 15.0,
            '이전 1차 득표율(%)': 19.5, '이전 2차 득표율(%)': 13.0,
            '1차 득표율(%)': 16.0, '2차 득표율(%)': 14.0,
            '지역구의석': 15, '1차 당선의석': 4, '2차 당선의석': 14,
            '비례지역구 의석(직접)': 24, '비례전국구 의석(직접)': 18,
            '이념위치(1-10)': 5.0,
        },
        {
            '정당명': '정당 D', '정당 상태': '기성',
            '이전 득표율(%)': 6.0, '득표율(%)': 8.0,
            '이전 1차 득표율(%)': 6.5, '이전 2차 득표율(%)': 0.0,
            '1차 득표율(%)': 8.5, '2차 득표율(%)': 0.0,
            '지역구의석': 2, '1차 당선의석': 0, '2차 당선의석': 2,
            '비례지역구 의석(직접)': 11, '비례전국구 의석(직접)': 15,
            '이념위치(1-10)': 2.0,
        },
        {
            '정당명': '정당 E', '정당 상태': '신설/분열',
            '이전 득표율(%)': 0.0, '득표율(%)': 4.5,
            '이전 1차 득표율(%)': 0.0, '이전 2차 득표율(%)': 0.0,
            '1차 득표율(%)': 4.5, '2차 득표율(%)': 0.0,
            '지역구의석': 0, '1차 당선의석': 0, '2차 당선의석': 0,
            '비례지역구 의석(직접)': 0, '비례전국구 의석(직접)': 0,
            '이념위치(1-10)': 9.0,
        },
    ]))


def get_hungary_2010_preset():
    """2010년 헝가리 총선 참고 프리셋 (3층 구조 테스트용)."""
    return clean_input_df(pd.DataFrame([
        {
            '정당명': '피데스-기민당 (Fidesz-KDNP)', '정당 상태': '기성',
            '이전 득표율(%)': 42.03, '득표율(%)': 52.73,
            '이전 1차 득표율(%)': 41.99, '이전 2차 득표율(%)': 46.65,
            '1차 득표율(%)': 53.43, '2차 득표율(%)': 53.81,
            '지역구의석': 173, '1차 당선의석': 119, '2차 당선의석': 54,
            '비례지역구 의석(직접)': 87, '비례전국구 의석(직접)': 3,
            '이념위치(1-10)': 8.0,
        },
        {
            '정당명': '헝가리 사회당 (MSZP)', '정당 상태': '기성',
            '이전 득표율(%)': 43.21, '득표율(%)': 19.30,
            '이전 1차 득표율(%)': 40.26, '이전 2차 득표율(%)': 46.62,
            '1차 득표율(%)': 21.28, '2차 득표율(%)': 28.60,
            '지역구의석': 2, '1차 당선의석': 0, '2차 당선의석': 2,
            '비례지역구 의석(직접)': 28, '비례전국구 의석(직접)': 29,
            '이념위치(1-10)': 3.5,
        },
        {
            '정당명': '요비크 (Jobbik)', '정당 상태': '기성',
            '이전 득표율(%)': 2.20, '득표율(%)': 16.67,
            '이전 1차 득표율(%)': 1.70, '이전 2차 득표율(%)': 0.0,
            '1차 득표율(%)': 16.36, '2차 득표율(%)': 12.26,
            '지역구의석': 0, '1차 당선의석': 0, '2차 당선의석': 0,
            '비례지역구 의석(직접)': 26, '비례전국구 의석(직접)': 21,
            '이념위치(1-10)': 9.5,
        },
        {
            '정당명': '다른 정치도 가능하다 (LMP)', '정당 상태': '신설/분열',
            '이전 득표율(%)': 0.0, '득표율(%)': 7.48,
            '이전 1차 득표율(%)': 0.0, '이전 2차 득표율(%)': 0.0,
            '1차 득표율(%)': 5.07, '2차 득표율(%)': 3.77,
            '지역구의석': 0, '1차 당선의석': 0, '2차 당선의석': 0,
            '비례지역구 의석(직접)': 5, '비례전국구 의석(직접)': 11,
            '이념위치(1-10)': 4.0,
        },
        {
            '정당명': '무소속/기타 (독립 당선 포함)', '정당 상태': '기성',
            '이전 득표율(%)': 12.56, '득표율(%)': 3.82,
            '이전 1차 득표율(%)': 16.05, '이전 2차 득표율(%)': 6.73,
            '1차 득표율(%)': 3.86, '2차 득표율(%)': 1.56,
            '지역구의석': 1, '1차 당선의석': 0, '2차 당선의석': 1,
            '비례지역구 의석(직접)': 0, '비례전국구 의석(직접)': 0,
            '이념위치(1-10)': 5.5,
        },
    ]))


# ==========================================
# --- 8. 선거제도 실행 통합 헬퍼 ---
# ==========================================
def run_election_model(
    df,
    election_system,
    total_seats,
    pr_seats,
    electoral_threshold,
    pr_method,
    premium_percent,
    allow_overhang,
    hungary_smd_target,
    hungary_reg_max,
    hungary_nat_min,
    hungary_direct_tier23,
):
    hungary_meta = None
    if election_system == "단순 비례대표제":
        res = calc_pure_pr(df, total_seats, electoral_threshold, pr_method, premium_percent)
    elif election_system == "병립형 비례대표제 (혼합형)":
        res = calc_parallel(df, pr_seats, electoral_threshold, pr_method)
    elif election_system == "연동형 비례대표제 (MMP)":
        res = calc_mmp(df, total_seats, electoral_threshold, pr_method, allow_overhang)
    elif election_system == "단기이양식 선호투표제 (STV 간이모델)":
        res = calc_stv_proxy(df, total_seats)
    elif election_system == "결선투표제 (1·2차 의석 직접 반영)":
        res = calc_two_round_direct(df)
    elif election_system == "단순다수제 (소선거구제 - 의석 직접 반영)":
        res = calc_fptp_direct(df)
    elif election_system == "헝가리식 3층 혼합형 (1990~2010)":
        res, hungary_meta = calc_hungary_3tier(
            df,
            smd_target_seats=hungary_smd_target,
            regional_max_seats=hungary_reg_max,
            national_min_seats=hungary_nat_min,
            threshold=electoral_threshold,
            use_direct_tier23=hungary_direct_tier23,
            comp_method=pr_method,
        )
    else:
        res = calc_pure_pr(df, total_seats, electoral_threshold, pr_method, 0)
    return res, hungary_meta


# ==========================================
# --- 9. Streamlit UI 렌더링 ---
# ==========================================
def main():
    st.set_page_config(page_title="의회 및 연정 구성 시뮬레이터 V 2.5.0", layout="wide")
    st.title("🏛️ 의회 및 연정 구성 시뮬레이터 (V 2.5.0)")

    if 'party_data' not in st.session_state:
        st.session_state.party_data = get_default_party_data()

    with st.sidebar:
        st.header("⚙️ 선거제도 및 시각화 설정")
        election_system = st.selectbox(
            "적용할 선거제도",
            [
                "단순 비례대표제",
                "병립형 비례대표제 (혼합형)",
                "연동형 비례대표제 (MMP)",
                "헝가리식 3층 혼합형 (1990~2010)",
                "단기이양식 선호투표제 (STV 간이모델)",
                "결선투표제 (1·2차 의석 직접 반영)",
                "단순다수제 (소선거구제 - 의석 직접 반영)",
            ],
        )

        diagram_style = st.radio(
            "의회 다이어그램 스타일",
            ["유럽 대륙식 아치 (점 기반)", "영국식 웨스트민스터 (사각형 기반)"],
        )

        apply_comparative_mode = st.toggle(
            "📊 제도 비교 모드 켜기",
            value=False,
            help="현재 선택한 제도와 단순 비례대표제(PR)의 결과를 나란히 대조합니다.",
        )

        st.divider()
        st.markdown("**📂 빠른 데이터 프리셋**")
        preset_col1, preset_col2 = st.columns(2)
        with preset_col1:
            if st.button("기본 가상 데이터", use_container_width=True):
                st.session_state.party_data = get_default_party_data()
                st.rerun()
        with preset_col2:
            if st.button("2010 헝가리 총선", use_container_width=True):
                st.session_state.party_data = get_hungary_2010_preset()
                st.rerun()

        st.divider()

        # 기본 파라미터 초기화
        pr_method = "최고평균법 (동트)"
        premium_percent = 0
        allow_overhang = True
        pr_seats = 150
        electoral_threshold = 5.0
        total_seats = 300
        hungary_smd_target = 176
        hungary_reg_max = 152
        hungary_nat_min = 58
        hungary_direct_tier23 = False

        if election_system in ["단순 비례대표제", "병립형 비례대표제 (혼합형)", "연동형 비례대표제 (MMP)"]:
            pr_method = st.selectbox(
                "비례대표 의석 배분 공식",
                ["최고평균법 (동트)", "최고평균법 (생-라귀)", "최대잔여법 (헤어 쿼터)"],
            )
        elif election_system == "헝가리식 3층 혼합형 (1990~2010)":
            hungary_mode = st.radio(
                "헝가리 2·3층 산출 방식",
                ["자동 3층 연산 (하겐바흐-비쇼프 2/3 + 보정 동트)", "3층 의석 직접 입력 반영"],
                help="자동 연산 시 20개 주 비례지역구 미배분 의석이 자동으로 비례전국구(최소 58석)에 이월됩니다.",
            )
            hungary_direct_tier23 = (hungary_mode == "3층 의석 직접 입력 반영")
            if not hungary_direct_tier23:
                pr_method = st.selectbox(
                    "제3층 비례전국구 배분 공식 (원형: 동트)",
                    ["최고평균법 (동트)", "최고평균법 (생-라귀)", "최대잔여법 (헤어 쿼터)"],
                )

        if election_system == "단순 비례대표제":
            apply_premium = st.checkbox("다수당 프리미엄 적용 (1위 당에 의석 선지급)")
            if apply_premium:
                premium_percent = st.slider("프리미엄 의석 비율 (%)", 10, 50, 50, 5)
            total_seats = st.number_input("의회 총 의석수", 50, 1000, 300)
            electoral_threshold = st.slider("봉쇄조항 (%)", 0.0, 10.0, 5.0, 0.5)

        elif election_system in ["병립형 비례대표제 (혼합형)", "연동형 비례대표제 (MMP)"]:
            district_seats = st.number_input("총 지역구 의석수 (참고 정원)", 0, 1000, 253)
            pr_seats = st.number_input("총 비례대표 의석수", 0, 1000, 47)
            total_seats = district_seats + pr_seats
            electoral_threshold = st.slider("봉쇄조항 (%)", 0.0, 10.0, 5.0, 0.5)
            if election_system == "연동형 비례대표제 (MMP)":
                allow_overhang = st.checkbox("초과의석 허용", value=True)
                st.caption("체크 해제 시 총 의석수에 맞춰 비례의석을 축소 조정합니다.")

        elif election_system == "헝가리식 3층 혼합형 (1990~2010)":
            hungary_smd_target = st.number_input("제1층: 결선 소선거구 정원 (기본 176석)", 1, 500, 176)
            hungary_reg_max = st.number_input("제2층: 비례지역구 최대 정원 (기본 152석)", 0, 500, 152)
            hungary_nat_min = st.number_input("제3층: 비례전국구 최소 정원 (기본 58석)", 0, 500, 58)
            total_seats = hungary_smd_target + hungary_reg_max + hungary_nat_min
            electoral_threshold = st.slider(
                "정당명부 봉쇄조항 (%) [1990년 4% / 1994~2010년 5%]",
                0.0,
                15.0,
                5.0,
                0.5,
            )
            st.caption(
                f"총 정원 {total_seats}석 구조: 소선거구({hungary_smd_target}) + "
                f"비례지역구(최대 {hungary_reg_max}) + 비례전국구(최소 {hungary_nat_min})"
            )

        elif election_system == "단기이양식 선호투표제 (STV 간이모델)":
            total_seats = st.number_input("의회 총 의석수", 50, 1000, 300)
            electoral_threshold = 0.0

        elif election_system in [
            "결선투표제 (1·2차 의석 직접 반영)",
            "단순다수제 (소선거구제 - 의석 직접 반영)",
        ]:
            electoral_threshold = 0.0
            st.info(
                "직접 반영 모드: 입력표의 당선 의석 합계가 총 의석으로 자동 집계되며, "
                "득표율은 갤러거 인덱스 및 파웰-터커 변동성 산출에 사용됩니다."
            )

    st.subheader("📊 정당 데이터 입력")
    st.caption(
        "• 일반 비례·소선거구·헝가리 정당명부: [이전 득표율(%), 득표율(%)] 사용  |  "
        "• 결선투표제·헝가리 1층 소선거구: [1/2차 득표율(%), 1차/2차 당선의석] 사용  |  "
        "• 헝가리 3층 직접 입력 모드 시 [비례지역구/비례전국구 의석(직접)] 열 반영"
    )

    df_to_edit = clean_input_df(st.session_state.party_data)
    edited_df = st.data_editor(
        df_to_edit,
        column_config={
            "정당 상태": st.column_config.SelectboxColumn(
                "정당 상태",
                options=["기성", "신설/분열", "소멸"],
                required=True,
            ),
            "이념위치(1-10)": st.column_config.NumberColumn(
                "이념위치(1-10)", min_value=1.0, max_value=10.0, step=0.5
            ),
        },
        num_rows="dynamic",
        use_container_width=True,
    )
    cleaned_edit = clean_input_df(edited_df)
    vote_col, prev_vote_col = get_metric_vote_columns(election_system, cleaned_edit)
    st.divider()

    # ==========================================
    # --- 분기 1: 제도 비교 모드 ---
    # ==========================================
    if apply_comparative_mode:
        st.subheader(f"⚖️ {election_system} vs 단순 비례대표제 비교")

        df_target, hungary_meta = run_election_model(
            cleaned_edit,
            election_system,
            total_seats,
            pr_seats,
            electoral_threshold,
            pr_method,
            premium_percent,
            allow_overhang,
            hungary_smd_target,
            hungary_reg_max,
            hungary_nat_min,
            hungary_direct_tier23,
        )

        actual_seats_target = int(df_target['최종의석'].sum())
        base_total_seats = actual_seats_target if actual_seats_target > 0 else total_seats
        df_base_input = cleaned_edit.copy()
        df_base_input['득표율(%)'] = df_base_input[vote_col]
        df_base = calc_pure_pr(df_base_input, base_total_seats, electoral_threshold, "최고평균법 (동트)", 0)
        actual_seats_base = int(df_base['최종의석'].sum())

        base_gal = calculate_gallagher_index(df_base, actual_seats_base, vote_col='득표율(%)')
        base_enp = calculate_enp(df_base, actual_seats_base)
        base_sys = classify_party_system_jung(df_base, actual_seats_base)

        target_gal = calculate_gallagher_index(df_target, actual_seats_target, vote_col=vote_col)
        target_enp = calculate_enp(df_target, actual_seats_target)
        target_sys = classify_party_system_jung(df_target, actual_seats_target)
        total_vol, vol_a, vol_b = calculate_powell_tucker_volatility(
            cleaned_edit, vote_col=vote_col, prev_vote_col=prev_vote_col
        )

        if hungary_meta is not None:
            st.info(
                f"🇭🇺 헝가리 3층 배분 내역 ({hungary_meta['mode']}): "
                f"제1층 소선거구 {hungary_meta['smd_seats']}석 + "
                f"제2층 비례지역구 {hungary_meta['regional_seats_allocated']}석 "
                f"(미배분 이월 {hungary_meta['rolled_over_seats']}석) + "
                f"제3층 비례전국구 {hungary_meta['national_seats_allocated']}석 = "
                f"총 {actual_seats_target}석"
            )

        compare_df = pd.DataFrame({
            '정당명': cleaned_edit['정당명'],
            f'기준 {vote_col}': cleaned_edit[vote_col].round(2).astype(str) + '%',
            '이념위치(1-10)': cleaned_edit['이념위치(1-10)'].round(1).astype(str),
            '단순 비례대표제 확보의석': df_base['최종의석'].astype(int).astype(str),
            f'{election_system} 확보의석': df_target['최종의석'].astype(int).astype(str),
        })

        metrics_rows = pd.DataFrame([
            {
                '정당명': '📊 갤러거 인덱스 (불비례성)',
                f'기준 {vote_col}': '-',
                '이념위치(1-10)': '-',
                '단순 비례대표제 확보의석': str(base_gal),
                f'{election_system} 확보의석': str(target_gal),
            },
            {
                '정당명': '🧩 정당체제 유형 (정병기)',
                f'기준 {vote_col}': '-',
                '이념위치(1-10)': '-',
                '단순 비례대표제 확보의석': f"{base_sys} ({base_enp})",
                f'{election_system} 확보의석': f"{target_sys} ({target_enp})",
            },
            {
                '정당명': f'📈 투표 변동성 (A: {vol_a}/B: {vol_b})',
                f'기준 {vote_col}': '-',
                '이념위치(1-10)': '-',
                '단순 비례대표제 확보의석': str(total_vol),
                f'{election_system} 확보의석': str(total_vol),
            },
        ])
        compare_df = pd.concat([compare_df, metrics_rows], ignore_index=True)

        st.markdown("##### 🏛️ 거시 지표 및 정당별 의석 비교표")
        st.dataframe(compare_df, hide_index=True, use_container_width=True)

        chart_df = compare_df.iloc[:-3]
        fig_compare = go.Figure()
        fig_compare.add_trace(
            go.Bar(
                x=chart_df['정당명'],
                y=chart_df['단순 비례대표제 확보의석'].astype(int),
                name='단순 비례대표제 (동트)',
                marker_color='rgb(55, 83, 109)',
            )
        )
        fig_compare.add_trace(
            go.Bar(
                x=chart_df['정당명'],
                y=chart_df[f'{election_system} 확보의석'].astype(int),
                name=election_system,
                marker_color='rgb(26, 118, 255)',
            )
        )
        fig_compare.update_layout(
            barmode='group',
            title='제도별 의석 배분 격차',
            xaxis_title='정당명',
            yaxis_title='확보 의석수',
            margin=dict(t=50, b=0, l=0, r=0),
        )
        st.plotly_chart(fig_compare, use_container_width=True)

        csv_data = compare_df.to_csv(index=False).encode('utf-8-sig')
        st.download_button(
            label="📥 통합 비교 데이터 CSV 다운로드",
            data=csv_data,
            file_name="선거제도_종합_비교결과.csv",
            mime="text/csv",
        )

    # ==========================================
    # --- 분기 2: 단일 선거제도 모드 ---
    # ==========================================
    else:
        result_df, hungary_meta = run_election_model(
            cleaned_edit,
            election_system,
            total_seats,
            pr_seats,
            electoral_threshold,
            pr_method,
            premium_percent,
            allow_overhang,
            hungary_smd_target,
            hungary_reg_max,
            hungary_nat_min,
            hungary_direct_tier23,
        )

        if not result_df.empty and int(result_df['최종의석'].sum()) > 0:
            actual_total_seats = int(result_df['최종의석'].sum())
            majority_req = (actual_total_seats // 2) + 1

            gallagher_val = calculate_gallagher_index(result_df, actual_total_seats, vote_col=vote_col)
            enp_val = calculate_enp(result_df, actual_total_seats)
            party_sys_val = classify_party_system_jung(result_df, actual_total_seats)
            total_vol, vol_a, vol_b = calculate_powell_tucker_volatility(
                cleaned_edit, vote_col=vote_col, prev_vote_col=prev_vote_col
            )

            banzhaf_dict = calculate_banzhaf_index(result_df, actual_total_seats)
            shapley_dict = calculate_shapley_shubik_index(result_df, actual_total_seats)

            col1, col2 = st.columns([1.25, 1])
            with col1:
                metric_col1, metric_col2, metric_col3 = st.columns(3)
                with metric_col1:
                    st.metric(
                        label="⚖️ 갤러거 인덱스",
                        value=f"{gallagher_val}",
                        help=f"산출 기준 득표율: {vote_col}",
                    )
                with metric_col2:
                    st.metric(
                        label="🧩 정당체제 (정병기, 2024)",
                        value=f"{party_sys_val}",
                        help=f"라크소-타게페라 ENP: {enp_val}",
                    )
                with metric_col3:
                    st.metric(
                        label="📈 총 투표 변동성",
                        value=f"{total_vol}",
                        help=f"파웰-터커 지수 (Type A: {vol_a} / Type B: {vol_b}, 기준: {vote_col})",
                    )

                if hungary_meta is not None:
                    st.info(
                        f"🇭🇺 **헝가리 3층 구조 배분 요약 ({hungary_meta['mode']})**\n\n"
                        f"- **제1층 (결선 소선거구):** {hungary_meta['smd_seats']}석\n"
                        f"- **제2층 (주별 비례지역구):** {hungary_meta['regional_seats_allocated']}석 "
                        f"(최대 {hungary_reg_max}석 중 미배분 **{hungary_meta['rolled_over_seats']}석** → 제3층 이월)\n"
                        f"- **제3층 (보정 비례전국구):** {hungary_meta['national_seats_allocated']}석 "
                        f"(기본 최소 {hungary_nat_min}석 + 이월분)\n"
                        f"- **총 의석 합계:** **{actual_total_seats}석**"
                    )

                st.divider()
                st.subheader("🏛️ 의회 다이어그램")
                if election_system == "연동형 비례대표제 (MMP)":
                    if actual_total_seats > total_seats:
                        st.warning(
                            f"초과의석 발생! 원래 정원({total_seats}석)에서 "
                            f"{actual_total_seats - total_seats}석 증가."
                        )
                    elif actual_total_seats < total_seats and not allow_overhang:
                        st.info(
                            f"초과의석 방지 작동: 목표 총 의석({total_seats}석)에 맞추어 "
                            "비례의석이 축소 배분되었습니다."
                        )

                fig_parliament = draw_parliament_chart(result_df, style=diagram_style)
                st.plotly_chart(fig_parliament, use_container_width=True)

                if election_system == "헝가리식 3층 혼합형 (1990~2010)":
                    base_cols = [
                        '정당명', vote_col, '소선거구 의석', '비례지역구 의석',
                        '비례전국구 의석', '최종의석', '이념위치(1-10)',
                    ]
                    if not hungary_direct_tier23:
                        base_cols.insert(5, '보정용 파편표(추정)')
                    df_display = result_df[base_cols].copy()
                else:
                    df_display = result_df[
                        ['정당명', vote_col, prev_vote_col, '최종의석', '이념위치(1-10)']
                    ].copy()

                df_display['반자프 지수'] = df_display['정당명'].map(banzhaf_dict).fillna(0.0)
                df_display['샤플리-슈빅'] = df_display['정당명'].map(shapley_dict).fillna(0.0)

                df_display[vote_col] = df_display[vote_col].round(2).astype(str) + '%'
                if prev_vote_col in df_display.columns:
                    df_display[prev_vote_col] = df_display[prev_vote_col].round(2).astype(str) + '%'
                df_display['최종의석'] = df_display['최종의석'].astype(int)
                df_display['이념위치(1-10)'] = df_display['이념위치(1-10)'].round(1)
                df_display['반자프 지수'] = df_display['반자프 지수'].astype(str) + '%'
                df_display['샤플리-슈빅'] = df_display['샤플리-슈빅'].astype(str) + '%'

                st.dataframe(
                    df_display.sort_values('최종의석', ascending=False),
                    hide_index=True,
                    use_container_width=True,
                )

            with col2:
                st.subheader(f"🤝 연립정부 시나리오 (과반: {majority_req}석)")
                coalitions = simulate_coalitions(result_df, actual_total_seats, shapley_dict)
                if coalitions:
                    for i, res in enumerate(coalitions[:5], 1):
                        with st.expander(f"[{i}순위] {', '.join(res['coalition'])}", expanded=(i == 1)):
                            st.write(f"- **합계 의석:** {res['total_seats']}석")
                            st.write(f"- **이념적 거리:** {res['ideological_spread']}")
                            st.write(f"- **내각 평균 이념 좌표:** {res['weighted_ideology']} (1: 좌파 ~ 10: 우파)")
                            st.write(f"- **연정 주도당(Formateur):** 👑 **{res['formateur']}**")
                            gamson_str = " / ".join([f"{p} {share}%" for p, share in res['gamson'].items()])
                            st.write(f"- **내각 지분(갬슨):** {gamson_str}")
                            st.progress(min(res['total_seats'] / actual_total_seats, 1.0))
                else:
                    st.error("과반수를 확보할 수 있는 연합 조합이 없습니다.")
        else:
            st.warning("의석 산출 조건에 맞는 데이터가 없습니다. 득표율 또는 당선 의석을 확인해 주세요.")


if __name__ == "__main__":
    main()
