
import streamlit as st
import pandas as pd
import numpy as np
import io
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.weightstats import DescrStatsW
from pptx import Presentation
from pptx.util import Inches, Pt

st.set_page_config(page_title="교차분석 MVP", layout="wide")

st.title("교차분석 테스트 앱 (MVP)")

@st.cache_data(show_spinner=False)
def load_excel(file):
    df_raw = pd.read_excel(file, sheet_name=0, header=0)
    # 헤더 복원: 'Unnamed'로 시작하는 열은 첫 행 값으로 대체
    first_row = df_raw.iloc[0].astype(str)
    new_cols = []
    for i, c in enumerate(df_raw.columns):
        if str(c).startswith("Unnamed"):
            label = first_row.iloc[i]
            new_cols.append(label if label and label != "nan" else c)
        else:
            new_cols.append(c)
    df = df_raw.copy()
    df.columns = new_cols
    # 첫 행이 라벨 행인 경우 제거(휴리스틱: '회원ID' 또는 '성별' 등이 첫 행에 텍스트인 경우)
    if df.iloc[0].astype(str).str.contains("회원|성별|연령|거주").any():
        df = df.iloc[1:].reset_index(drop=True)
    # 기본 전처리: 공백 트림
    df = df.applymap(lambda x: x.strip() if isinstance(x, str) else x)
    return df

def detect_types(df):
    types = {}
    for c in df.columns:
        s = df[c]
        # 숫자형이면서 정수 범주 적고 1~7 등인 경우: 척도 후보
        if pd.api.types.is_numeric_dtype(s):
            uniq = s.dropna().unique()
            if len(uniq) <= 7 and set(pd.Series(uniq).dropna().astype(int).astype(float)) \
               .issubset(set([1,2,3,4,5,6,7])):
                types[c] = "scale"
            else:
                types[c] = "numeric"
        else:
            # 텍스트 카테고리
            types[c] = "categorical"
    return types

def guess_multi_groups(df):
    # 다중응답 묶음 추정: 같은 접두사(중복 단어 앞부분)로 그룹핑(간단 휴리스틱)
    groups = {}
    for c in df.columns:
        if " " in c:
            prefix = c.split("_")[0].split(" ")[0]
        else:
            prefix = c.split("_")[0]
        groups.setdefault(prefix, []).append(c)
    # 그룹 중에서 3개 이상이고 값이 대부분 0/1/NaN이면 다중응답으로 간주
    multi = {}
    for g, cols in groups.items():
        if len(cols) >= 3:
            subset = df[cols]
            # 0/1/NaN 비율
            vals = pd.unique(subset.stack(dropna=True))
            if set(vals).issubset({0,1,0.0,1.0,"0","1"}):
                multi[g] = cols
    return multi

def apply_filters(df, filters):
    mask = pd.Series([True]*len(df))
    for f in filters:
        col = f["col"]
        op = f["op"]
        val = f["val"]
        if op == "==":
            mask &= (df[col] == val)
        elif op == "!=":
            mask &= (df[col] != val)
        elif op == ">=":
            mask &= (pd.to_numeric(df[col], errors="coerce") >= float(val))
        elif op == "<=":
            mask &= (pd.to_numeric(df[col], errors="coerce") <= float(val))
        elif op == "in":
            mask &= df[col].isin(val if isinstance(val, list) else [val])
        elif op == "not in":
            mask &= ~df[col].isin(val if isinstance(val, list) else [val])
    return df[mask].copy()

def compute_equal_weights(df, mode, gender_col, age_col):
    w = np.ones(len(df), dtype=float)
    if mode == "none":
        return w
    if mode in ["gender", "age"]:
        key_col = gender_col if mode=="gender" else age_col
        levels = df[key_col].dropna().unique().tolist()
        counts = df[key_col].value_counts(dropna=True)
        G = len(levels)
        total = counts.sum()
        for i, v in enumerate(df[key_col]):
            if pd.isna(v) or v not in counts:
                w[i] = 0.0
            else:
                w[i] = (total / (G * counts[v]))
        # normalize to mean 1
        w = w * (len(w) / (w.sum() if w.sum()!=0 else 1.0))
        return w
    if mode == "gender*age":
        # raking 간단 근사: 5회 반복
        w = np.ones(len(df), dtype=float)
        for _ in range(5):
            # gender
            if gender_col in df.columns:
                counts = pd.Series(0.0, index=df[gender_col].dropna().unique())
                for g in counts.index:
                    counts[g] = w[(df[gender_col]==g).values].sum()
                target = 1.0/len(counts) if len(counts)>0 else 0.0
                for g in counts.index:
                    if counts[g] > 0:
                        factor = target / (counts[g]/w.sum())
                        w[(df[gender_col]==g).values] *= factor
            # age
            if age_col in df.columns:
                counts = pd.Series(0.0, index=df[age_col].dropna().unique())
                for a in counts.index:
                    counts[a] = w[(df[age_col]==a).values].sum()
                target = 1.0/len(counts) if len(counts)>0 else 0.0
                for a in counts.index:
                    if counts[a] > 0:
                        factor = target / (counts[a]/w.sum())
                        w[(df[age_col]==a).values] *= factor
        # normalize
        w = w * (len(w) / (w.sum() if w.sum()!=0 else 1.0))
        return w
    return w

def cross_categorical(df, indep, dep, weights=None):
    # Base n: indep 응답자 수
    valid_mask = df[indep].notna()
    base_n_by_group = df.loc[valid_mask].groupby(indep).size()
    ct = pd.crosstab(df[indep], df[dep], dropna=False)
    # 비율: indep 그룹별 분모
    pct = ct.div(base_n_by_group, axis=0) * 100
    # 카이제곱
    try:
        chi2, p, dof, exp = stats.chi2_contingency(ct, correction=False)
        # 기대빈도 <5 경고 비율
        exp_small = (exp < 5).sum() / exp.size
        V = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1))) if min(ct.shape) > 1 else np.nan
    except Exception:
        chi2, p, dof, exp_small, V = np.nan, np.nan, np.nan, np.nan, np.nan
    return ct, pct, base_n_by_group, {"chi2":chi2,"p":p,"dof":dof,"exp_small_ratio":exp_small,"cramers_v":V}

def kruskal_scale(df, group_col, scale_col):
    # 그룹별 수치 배열
    data = [pd.to_numeric(g[scale_col], errors="coerce").dropna().values for _, g in df.groupby(group_col)]
    labels = [str(k) for k,_ in df.groupby(group_col)]
    if sum([len(x)>0 for x in data]) >= 2:
        try:
            H, p = stats.kruskal(*data)
        except Exception:
            H, p = np.nan, np.nan
    else:
        H, p = np.nan, np.nan
    # 요약(평균/중앙)
    summary = df.groupby(group_col)[scale_col].agg(["count","mean","median"])
    return summary, {"H":H,"p":p,"labels":labels}

# Sidebar
st.sidebar.header("1) 데이터 업로드")
up = st.sidebar.file_uploader("엑셀 파일(.xlsx)", type=["xlsx"])

if up is not None:
    df = load_excel(up)
    st.success(f"데이터 로드: {df.shape[0]}명 × {df.shape[1]}열")
    types = detect_types(df)
    multi = guess_multi_groups(df)

    with st.expander("미리보기", expanded=False):
        st.dataframe(df.head(10), use_container_width=True)

    st.sidebar.header("2) 가중치 설정")
    gender_col = st.sidebar.selectbox("성별 컬럼 선택", ["(없음)"] + list(df.columns))
    age_col = st.sidebar.selectbox("연령(구간) 컬럼 선택", ["(없음)"] + list(df.columns))
    weight_mode = st.sidebar.selectbox("가중치 모드", ["none","gender","age","gender*age"])
    if weight_mode != "none":
        st.sidebar.caption("선택된 축의 집단을 균등하게 간주하여 자동 보정합니다(퍼센트 입력 불필요).")

    st.sidebar.header("3) 필터(선택)")
    filter_col = st.sidebar.selectbox("컬럼", ["(없음)"] + list(df.columns))
    filters = []
    if filter_col != "(없음)":
        op = st.sidebar.selectbox("연산자", ["==","!=",">=","<=","in","not in"])
        if op in ["in","not in"]:
            vals = st.sidebar.multiselect("값 선택", sorted(df[filter_col].dropna().unique().astype(str)))
            if st.sidebar.button("필터 추가"):
                filters.append({"col":filter_col,"op":op,"val":vals})
        else:
            val = st.sidebar.text_input("값 입력(텍스트/숫자)")
            if st.sidebar.button("필터 추가"):
                filters.append({"col":filter_col,"op":op,"val":val})
    st.sidebar.write("현재 필터:", filters)

    st.header("교차분석")
    indep = st.selectbox("독립변수(행)", list(df.columns))
    dep = st.selectbox("종속변수(열/값)", list(df.columns))

    # 적용
    df_f = apply_filters(df, filters) if filters else df.copy()

    # 가중치
    w = np.ones(len(df_f))
    if weight_mode != "none":
        gc = None if gender_col=="(없음)" else gender_col
        ac = None if age_col=="(없음)" else age_col
        w = compute_equal_weights(df_f, weight_mode if gc or ac else "none",
                                  gc if gc else "", ac if ac else "")

    # 분석
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("범주형×범주형 (교차표/카이제곱)")
        try:
            ct, pct, base, stats_dict = cross_categorical(df_f, indep, dep, weights=None)
            st.write("Base n(행 그룹별):")
            st.write(base)
            st.write("교차표(빈도):")
            st.dataframe(ct)
            st.write("교차표(비율, %):")
            st.dataframe(pct.round(1))
            st.write(f"χ²={stats_dict['chi2']:.3f}, dof={stats_dict['dof']}, p={stats_dict['p']:.4f}, "
                     f"Cramér's V={stats_dict['cramers_v']:.3f}, 기대빈도<5 비율={stats_dict['exp_small_ratio']:.2%}")
        except Exception as e:
            st.info(f"범주형×범주형 계산 불가: {e}")

    with col2:
        st.subheader("범주형×척도 (Kruskal–Wallis 요약)")
        try:
            summary, kw = kruskal_scale(df_f, indep, dep)
            st.dataframe(summary.round(3))
            st.write(f"H={kw['H']:.3f}, p={kw['p']:.4f}")
        except Exception as e:
            st.info(f"범주형×척도 계산 불가: {e}")

    # 내보내기
    st.header("내보내기")
    if st.button("Excel로 저장"):
        out = io.BytesIO()
        with pd.ExcelWriter(out, engine="openpyxl") as xw:
            df_f.to_excel(xw, sheet_name="filtered_data", index=False)
            # 교차표 저장
            try:
                ct, pct, base, stats_dict = cross_categorical(df_f, indep, dep)
                ct.to_excel(xw, sheet_name="crosstab_freq")
                pct.to_excel(xw, sheet_name="crosstab_pct")
                pd.DataFrame({"base_n":base}).to_excel(xw, sheet_name="base_n")
                pd.DataFrame(stats_dict, index=[0]).to_excel(xw, sheet_name="stats")
            except Exception:
                pass
        st.download_button("다운로드: 분석결과.xlsx", data=out.getvalue(), file_name="analysis_output.xlsx")

    if st.button("PPT로 저장(MVP 1장)"):
        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[5])
        title = slide.shapes.title if slide.shapes.title else slide.shapes.add_textbox(Inches(0.5), Inches(0.2), Inches(8), Inches(0.5))
        if hasattr(title, "text_frame"):
            title.text = "교차분석 결과 (MVP)"
        # 간단 표 붙이기
        rows, cols = 3, 3
        table = slide.shapes.add_table(rows, cols, Inches(0.5), Inches(1.2), Inches(8.5), Inches(2.5)).table
        table.cell(0,0).text = "설정 요약"
        table.cell(1,0).text = f"독립변수: {indep}"
        table.cell(1,1).text = f"종속변수: {dep}"
        table.cell(2,0).text = f"필터 수: {len(filters)}"
        bio = io.BytesIO()
        prs.save(bio)
        st.download_button("다운로드: 결과.pptx", data=bio.getvalue(), file_name="analysis_output.pptx")
