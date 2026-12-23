import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import io
import re
import numpy as np
from style_presets import init_default, render_preset_ui

st.set_page_config(page_title="GPC Data Visualization", layout="wide")

st.markdown("""
<style>
    div[data-testid="stFileUploader"] section {
        padding: 5rem 2rem;
        min-height: 250px;
        border-width: 2px;
    }

    div[data-testid="stDataFrame"] {
        color: black !important;
    }
    div[data-testid="stDataFrame"] table {
        color: black !important;
    }
    div[data-testid="stDataFrame"] th {
        color: black !important;
    }
    div[data-testid="stDataFrame"] td {
        color: black !important;
    }
    div[data-testid="stDataFrame"] [data-testid="styled-table"] {
        background-color: white;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("#### ゲル浸透クロマトグラフィー(GPC) データ可視化・比較ツール")
st.caption("複数のGPCデータファイルの波形を重ねて描画し、分子量データの表表示、及びグラフのカスタマイズが可能です。")
st.divider()

if 'expanded_tables' not in st.session_state:
    st.session_state.expanded_tables = {}

def get_series_name(filename):
    match = re.search(r"(_\d{8})\.txt$", filename, re.IGNORECASE)
    if match:
        return filename[:match.start()]
    elif filename.lower().endswith(".txt"):
        return filename[:-4]
    return filename

def decode_text(file_content):
    """LabSolutionsの出力はShift-JIS(cp932)のことが多いので、UTF-8で読めなければcp932で読む"""
    for enc in ("utf-8-sig", "cp932"):
        try:
            return file_content.decode(enc)
        except UnicodeDecodeError:
            continue
    return file_content.decode("utf-8", errors="replace")


def _is_numeric_row(line):
    parts = re.split(r"[\t,]", line.strip())
    if len(parts) < 2:
        return False
    try:
        float(parts[0])
        float(parts[1])
        return True
    except ValueError:
        return False


def _find_section(lines, pattern):
    """[LC Chromatogram(AD2)] のような見出し行を探す。AD2 があれば優先し、なければ他の検出器の見出しを使う"""
    preferred, fallback = -1, -1
    for i, line in enumerate(lines):
        m = re.search(pattern, line)
        if m:
            if "(AD2)" in m.group(0) and preferred == -1:
                preferred = i
            elif fallback == -1:
                fallback = i
    return preferred if preferred != -1 else fallback


@st.cache_data(show_spinner=False)
def parse_gpc_file(file_content, filename):
    lines = decode_text(file_content).splitlines()

    df_chrom = pd.DataFrame()
    df_mw = pd.DataFrame()

    idx_mw = _find_section(lines, r"\[Average Molecular Weight Table\(.*?\)\]")
    idx_chrom = _find_section(lines, r"\[LC Chromatogram\(.*?\)\]")

    if idx_mw != -1:
        header_idx = -1
        for i in range(idx_mw, min(idx_mw + 10, len(lines))):
            if "Mn" in lines[i] or "Mw" in lines[i]:
                header_idx = i
                break

        if header_idx != -1:
            table_lines = [lines[header_idx]]
            for i in range(header_idx + 2, min(header_idx + 50, len(lines))):
                if not lines[i].strip():
                    break
                table_lines.append(lines[i])

            table_str = "\n".join(table_lines)
            try:
                temp_df = pd.read_csv(io.StringIO(table_str), sep='\t', engine='python')
                if len(temp_df.columns) <= 1:
                    temp_df = pd.read_csv(io.StringIO(table_str), sep=',', engine='python')

                req_cols = []
                rename_map = {}
                for col in temp_df.columns:
                    col_str = str(col).strip()
                    if col_str in ["Mn", "Mw", "%"]:
                        req_cols.append(col)
                        rename_map[col] = col_str
                    elif col_str == "Mw/Mn":
                        req_cols.append(col)
                        rename_map[col] = "Ð"

                if req_cols:
                    df_mw = temp_df[req_cols].rename(columns=rename_map)
                    for col in df_mw.columns:
                        if col in ["Mn", "Mw", "Ð", "%"]:
                            df_mw[col] = pd.to_numeric(df_mw[col], errors='coerce')
                    df_mw = df_mw.dropna(how='all').reset_index(drop=True)
            except Exception as e:
                pass

    # Parse Chromatogram
    if idx_chrom != -1:
        # 見出しの下にある設定行 (Interval, # of Points など) を飛ばし、数値が2つ並ぶ最初の行からを波形データとする。
        # 見つからない場合は従来どおり見出しの8行下から読む。
        start_idx = idx_chrom + 8
        for i in range(idx_chrom + 1, min(idx_chrom + 40, len(lines))):
            if _is_numeric_row(lines[i]):
                start_idx = i
                break
        if start_idx < len(lines):
            chrom_lines = []
            for i in range(start_idx, len(lines)):
                line = lines[i].strip()
                if not line: # 空行があったら終了
                    break
                chrom_lines.append(line)

            if chrom_lines:
                data_str = "\n".join(chrom_lines)
                try:
                    df_c = pd.read_csv(io.StringIO(data_str), sep='\t', header=None, engine='python')
                    if len(df_c.columns) <= 1:
                        df_c = pd.read_csv(io.StringIO(data_str), sep=',', header=None, engine='python')

                    if len(df_c.columns) >= 2:
                        df_c = df_c.iloc[:, [0, 1]]
                        df_c.columns = ["Retention time [min]", "Intensity"]
                        df_c["Retention time [min]"] = pd.to_numeric(df_c["Retention time [min]"], errors='coerce')
                        df_c["Intensity"] = pd.to_numeric(df_c["Intensity"], errors='coerce')
                        df_chrom = df_c.dropna()
                except Exception as e:
                    pass

    return df_chrom, df_mw


@st.cache_data(show_spinner=False)
def normalize_data(df, x_min, x_max):
    # Retrieve data within visible limits using strictly valid numeric boundaries
    mask = (df["Retention time [min]"] >= x_min) & (df["Retention time [min]"] <= x_max)
    sub_df = df[mask]

    if not sub_df.empty:
        min_val = sub_df["Intensity"].min()
        max_val = sub_df["Intensity"].max()
        val_range = max_val - min_val

        # Avoid division by 0 if range is somehow 0
        if val_range != 0:
            df["Intensity_Norm"] = (df["Intensity"] - min_val) / val_range
        else:
            df["Intensity_Norm"] = df["Intensity"] - min_val
    else:
        # Failsafe if data is totally outside limits
        df["Intensity_Norm"] = df["Intensity"] - df["Intensity"].min()
        val_range = df["Intensity"].max() - df["Intensity"].min()
        if val_range != 0:
            df["Intensity_Norm"] = df["Intensity_Norm"] / val_range

    return df


import pickle
from safe_pickle import safe_loads

# --- Main App ---
col_up1, col_up2 = st.columns(2)
with col_up1:
    uploaded_files = st.file_uploader("GPCデータファイル (.txt) をドラッグ＆ドロップ", type=["txt"], accept_multiple_files=True)
with col_up2:
    project_file = st.file_uploader("💾 プロジェクトファイルの復元 (.gpc)", type=["gpc"])

if not uploaded_files and project_file is None:
    st.markdown("""
    <style>
        div[data-testid="stFileUploader"] section {
            padding: 5rem 2rem;
            min-height: 250px;
            border-width: 2px;
        }
    </style>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <style>
        div[data-testid="stFileUploader"] section {
            padding: 1rem 1rem;
            min-height: 80px;
        }
    </style>
    """, unsafe_allow_html=True)

data_dict = {}

if project_file is not None:
    try:
        project_data = safe_loads(project_file.getvalue())
        data_dict = project_data.get('data_dict', {})
        loaded_state = project_data.get('session_state', {})

        # １回だけセッションステートを復元する
        if st.session_state.get('last_loaded_project') != project_file.name:
            # 現在のセッションをクリア（必要なもの以外）して上書き
            st.session_state.clear()
            for k, v in loaded_state.items():
                st.session_state[k] = v
            st.session_state['last_loaded_project'] = project_file.name
            st.rerun()
    except Exception as e:
        st.error(f"プロジェクトの読み込みに失敗しました: {e}")
elif uploaded_files:
    for file in uploaded_files:
        try:
            file_bytes = file.getvalue()
            df_chrom, df_mw = parse_gpc_file(file_bytes, file.name)

            if not df_chrom.empty:
                series_name = get_series_name(file.name)
                data_dict[file.name] = {
                    'series_name': series_name,
                    'df_chrom': df_chrom,
                    'df_mw': df_mw
                }
            else:
                st.warning(f"{file.name}: クロマトグラムデータが見つかりませんでした。LabSolutionsでASCII出力したファイルに [LC Chromatogram(...)] の見出しと数値データがあるかご確認ください。")
        except Exception as e:
            st.error(f"{file.name} の読み込みに失敗しました: {e}")

else:
    st.info("💡 サイドバーやメイン画面からデータファイル (.txt) または保存したプロジェクト (.gpc) をアップロードしてください。")

if True:
    if data_dict:
        # --- Sidebar settings ---
        if st.sidebar.button("🔄 設定を初期状態に戻す"):
            # Clear all session state variables to reset the app
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()

        st.sidebar.divider()
        st.sidebar.header("📑 凡例・グラフの表示順")

        file_names = list(data_dict.keys())
        # 新規ファイル追加等の変化があれば順番リストを更新
        if 'ordered_files' not in st.session_state or set(st.session_state.ordered_files) != set(file_names):
            st.session_state.ordered_files = file_names

        st.sidebar.markdown("ファイルの順番を「▲」「▼」で入れ替え、✔で表示/非表示を切り替えられます。")

        ordered_files = []
        for i, filename in enumerate(st.session_state.ordered_files):
            col1, col2, col3 = st.sidebar.columns([6, 2, 2])
            with col1:
                is_checked = st.checkbox(data_dict[filename]['series_name'], value=st.session_state.get(f"vis_{filename}", True), key=f"vis_chk_{filename}")
                st.session_state[f"vis_{filename}"] = is_checked
                if is_checked:
                    ordered_files.append(filename)
            with col2:
                if i > 0:
                    if st.button("▲", key=f"up_{filename}"):
                        st.session_state.ordered_files[i-1], st.session_state.ordered_files[i] = st.session_state.ordered_files[i], st.session_state.ordered_files[i-1]
                        st.rerun()
            with col3:
                if i < len(st.session_state.ordered_files) - 1:
                    if st.button("▼", key=f"down_{filename}"):
                        st.session_state.ordered_files[i+1], st.session_state.ordered_files[i] = st.session_state.ordered_files[i], st.session_state.ordered_files[i+1]
                        st.rerun()

        # --- Display MW Tables ---
        st.subheader("📊 分子量データ (Average Molecular Weight Table)")
        for filename in ordered_files:
            data = data_dict[filename]
            df_mw = data['df_mw']
            if not df_mw.empty:
                col1, col2 = st.columns([8, 2])

                with col1:
                    st.markdown(f"**{data['series_name']}**")

                if filename not in st.session_state.expanded_tables:
                    st.session_state.expanded_tables[filename] = False

                is_expanded = st.session_state.expanded_tables[filename]

                with col2:
                    if len(df_mw) > 2:
                        btn_label = "一部隠す" if is_expanded else "すべて表示"
                        if st.button(btn_label, key=f"btn_{filename}"):
                            st.session_state.expanded_tables[filename] = not is_expanded
                            st.rerun()

                max_idx = None
                if "%" in df_mw.columns:
                    max_idx = df_mw['%'].idxmax()

                def styler_func(row):
                    styles = []
                    for col in row.index:
                        if row.name == max_idx and col in ['Mn', 'Ð']:
                            styles.append('background-color: yellow; color: black;')
                        else:
                            styles.append('color: black;')
                    return styles

                display_df = df_mw if is_expanded or len(df_mw) <= 2 else df_mw.head(2)
                st.dataframe(display_df.style.apply(styler_func, axis=1), hide_index=True, use_container_width=True)

        # --- Sidebar settings ---
        st.sidebar.header("🎨 グラフ設定")

        # 横軸表示範囲の手入力
        st.sidebar.subheader("横軸範囲の指定 (Retention time)")
        col_x_min, col_x_max = st.sidebar.columns(2)
        with col_x_min:
            x_range_min = st.number_input("最小値", value=15.0, step=1.0, format="%.1f", key="ui_x_min")
        with col_x_max:
            x_range_max = st.number_input("最大値", value=19.0, step=1.0, format="%.1f", key="ui_x_max")

        if x_range_min >= x_range_max:
            st.sidebar.error("最大値は最小値より大きい値を指定してください。")
            x_range_max = x_range_min + 1.0

        _rt_all = pd.concat([d['df_chrom']["Retention time [min]"] for d in data_dict.values()])
        st.sidebar.caption(f"読み込んだデータの保持時間: {_rt_all.min():g} 〜 {_rt_all.max():g} min")

        # スタイルプリセットの対象となる設定の初期値
        style_defaults = {
            "ui_tick_interval": 1.0,
            "ui_title_font": 20,
            "ui_tick_font": 18,
            "ui_legend_font": 14,
            "ui_line_width": 2.5,
            "ui_peak_line_width": 1.5,
            "ui_show_yaxis": False,
            "ui_show_legend": True,
            "ui_img_format": "svg",
            "ui_export_width": 500,
            "ui_export_height": 320,
        }
        for k, v in style_defaults.items():
            init_default(k, v)

        tick_interval = st.sidebar.number_input("横軸メモリの間隔", min_value=0.1, max_value=10.0, step=1.0, key="ui_tick_interval")

        st.sidebar.divider()
        st.sidebar.subheader("フォント設定")
        axis_title_font_size = st.sidebar.number_input("軸タイトルの文字サイズ", min_value=10, max_value=80, step=1, key="ui_title_font")
        axis_tick_font_size = st.sidebar.number_input("軸ラベル(数値)の文字サイズ", min_value=10, max_value=80, step=1, key="ui_tick_font")
        legend_font_size = st.sidebar.number_input("凡例の文字サイズ", min_value=8, max_value=80, step=1, key="ui_legend_font")

        st.sidebar.divider()
        st.sidebar.subheader("線の設定")
        line_width = st.sidebar.number_input("クロマトグラムの線の太さ", min_value=0.5, max_value=10.0, step=0.5, format="%.1f", key="ui_line_width")
        peak_line_width = st.sidebar.number_input("ピークトップ線の太さ", min_value=0.5, max_value=10.0, step=0.5, format="%.1f", key="ui_peak_line_width")

        st.sidebar.divider()
        show_yaxis = st.sidebar.checkbox("縦軸（強度数値）を表示", key="ui_show_yaxis")

        st.sidebar.subheader("凡例の設定")
        show_legend_ui = st.sidebar.checkbox("グラフ右上の凡例を表示", key="ui_show_legend")
        legend_x = st.sidebar.slider("凡例の横位置 (X座標)", min_value=0.0, max_value=1.1, value=st.session_state.get("legend_pos_x", 0.99), step=0.01, key="ui_legend_x")
        legend_y = st.sidebar.slider("凡例の縦位置 (Y座標)", min_value=0.0, max_value=1.1, value=st.session_state.get("legend_pos_y", 0.99), step=0.01, key="ui_legend_y")

        st.sidebar.divider()
        st.sidebar.header("📝 テキストメモ (アノテーション)")
        st.sidebar.markdown("グラフ上に任意のテキストを追加できます。")
        num_annotations = st.sidebar.number_input("追加するメモの数", min_value=0, max_value=10, value=0, step=1, key="ui_num_annotations")
        annotations = []
        for i in range(num_annotations):
            with st.sidebar.expander(f"メモ {i+1}"):
                show_ann = st.checkbox("このメモを表示する", value=True, key=f"ann_show_{i}")
                text = st.text_input(f"表示テキスト", value=f"Memo {i+1}", key=f"ann_text_{i}")
                font_size = st.number_input("文字サイズ", min_value=8, max_value=80, value=14, step=1, key=f"ann_s_{i}")
                color_ann = st.color_picker("文字色", value="#000000", key=f"ann_c_{i}")

                # 手動スライダーに変更
                ann_x = st.slider("X座標", min_value=-0.1, max_value=1.1, value=st.session_state.get(f"ann_pos_x_{i}", 0.5), step=0.01, key=f"ui_ann_x_{i}")
                ann_y = st.slider("Y座標", min_value=-0.1, max_value=1.1, value=st.session_state.get(f"ann_pos_y_{i}", 0.5), step=0.01, key=f"ui_ann_y_{i}")

                if show_ann:
                    # stateにも念のため同期させておく
                    st.session_state[f"ann_pos_x_{i}"] = ann_x
                    st.session_state[f"ann_pos_y_{i}"] = ann_y

                    annotations.append({
                        'idx': i,
                        'text': text,
                        'x': ann_x,
                        'y': ann_y,
                        'font_size': font_size,
                        'color': color_ann
                    })

        st.sidebar.divider()
        st.sidebar.header("💾 保存設定")
        img_format = st.sidebar.radio("カメラアイコンでの保存形式", ["svg", "png"], key="ui_img_format")
        col_w, col_h = st.sidebar.columns(2)
        with col_w:
            export_width = st.number_input("出力幅 (px)", min_value=200, max_value=3000, step=50, key="ui_export_width")
        with col_h:
            export_height = st.number_input("出力高さ (px)", min_value=200, max_value=3000, step=50, key="ui_export_height")

        st.sidebar.divider()
        render_preset_ui(
            "gpc",
            style_keys=list(style_defaults.keys()),
            defaults=style_defaults,
            color_keys=[f"color_{fn}" for fn in data_dict.keys()],
        )

        st.sidebar.divider()
        st.sidebar.header("⚙ 各データの設定 (色・Y軸オフセット)")

        file_settings = {}

        for i, filename in enumerate(ordered_files):
            data = data_dict[filename]
            series_name = data['series_name']
            with st.sidebar.expander(f"設定: {series_name}"):
                custom_legend_name = st.text_input("凡例の表示名", value=st.session_state.get(f"legend_name_{filename}", series_name), key=f"legend_input_{filename}")
                st.session_state[f"legend_name_{filename}"] = custom_legend_name

                init_default(f"color_{filename}", "#000000")
                color = st.color_picker("線の色", key=f"color_{filename}")

                diff_y = 1.0 # Normalized range is 0 to 1, thus diff_y is approx 1
                # ファイルが多いと初期値 (-1.5 x 順番) がスライダーの範囲外になりエラーになるため、本数に応じて広げる
                max_y_offset = max(diff_y * 10.0, 1.5 * len(ordered_files) + 1.0)
                step_y = 0.1

                # 逆順をやめ、そのままのインデックスで負の方向にずらしていく（-1.5刻み）
                # 0番目のファイルが一番上(0.0)、1番目が下(-1.5)、2番目がさらに下(-3.0)となるようにする
                default_y = float(-i * 1.5)

                # スライダーのキーを `y_offset_pos_{i}` に固定することで、
                # 凡例の順番 1番目〜N番目 それぞれの高さ設定自体は維持され、
                # 中身のファイルだけが入れ替わる（期待通りのスワップ動作になる）
                slider_key = f"y_offset_pos_{i}"
                if slider_key not in st.session_state:
                    st.session_state[slider_key] = default_y
                st.session_state[slider_key] = min(max(float(st.session_state[slider_key]), -max_y_offset), max_y_offset)

                y_offset = st.slider("Y軸 オフセット (標準化後)", min_value=float(-max_y_offset), max_value=float(max_y_offset), value=float(st.session_state[slider_key]), step=step_y, key=slider_key)

                st.markdown("##### 📍 ピークトップ線設定")
                peak_enable = st.checkbox("ピークトップ（縦線）を表示", value=False, key=f"peak_enable_{filename}")
                peak_color = st.color_picker("線の色", value="#808080", key=f"peak_color_{filename}") # デフォルト灰色
                # dashの設定（実線がデフォルト）
                peak_dash = st.selectbox("線の種類", ["solid", "dash", "dot", "dashdot"], index=0, key=f"peak_dash_{filename}")

                file_settings[filename] = {
                    'color': color,
                    'y_offset': y_offset,
                    'peak_enable': peak_enable,
                    'peak_color': peak_color,
                    'peak_dash': peak_dash
                }

        # --- Plotting ---
        st.markdown("---")
        st.subheader("📈 クロマトグラム")
        fig = go.Figure()

        global_y_min = float('inf')
        global_y_max = float('-inf')

        traces_to_add = []
        shapes_to_add = []

        for filename in ordered_files:
            data = data_dict[filename]
            df = data['df_chrom'].copy()

            # 使用する凡例名（ユーザーが変更していればそれを適用）
            mapped_series_name = st.session_state.get(f"legend_name_{filename}", data['series_name'])

            settings = file_settings[filename]

            # 見えている範囲におけるグラフの最大値と最小値の差が等しくなるように標準化 (0 ~ 1)
            df = normalize_data(df, float(x_range_min), float(x_range_max))

            # SVGエクスポート時に横軸外へ線がはみ出すのを防ぐため、
            # x_range_min / x_range_max で線形補間した端点を追加した上で、
            # 範囲外のデータを物理的に除去する。
            x_min_val = float(x_range_min)
            x_max_val = float(x_range_max)

            df_sorted = df.sort_values("Retention time [min]").reset_index(drop=True)
            x_col = df_sorted["Retention time [min]"]
            y_col = df_sorted["Intensity_Norm"]

            def interp_boundary(x_col, y_col, x_bound, side):
                """境界x_boundでy値を線形補間してDataFrameの行として返す。
                side='left': x_bound より右のデータの直前点を使う
                side='right': x_bound より左のデータの直後点を使う"""
                if side == 'left':
                    idx_after = x_col.searchsorted(x_bound, side='right')
                    if idx_after == 0 or idx_after >= len(x_col):
                        return None
                    x0, x1 = x_col.iloc[idx_after - 1], x_col.iloc[idx_after]
                    y0, y1 = y_col.iloc[idx_after - 1], y_col.iloc[idx_after]
                else:  # right
                    idx_before = x_col.searchsorted(x_bound, side='left') - 1
                    if idx_before < 0 or idx_before + 1 >= len(x_col):
                        return None
                    x0, x1 = x_col.iloc[idx_before], x_col.iloc[idx_before + 1]
                    y0, y1 = y_col.iloc[idx_before], y_col.iloc[idx_before + 1]
                if x1 == x0:
                    return None
                y_interp = y0 + (y1 - y0) * (x_bound - x0) / (x1 - x0)
                return pd.DataFrame({"Retention time [min]": [x_bound], "Intensity_Norm": [y_interp]})

            left_pt = interp_boundary(x_col, y_col, x_min_val, 'left')
            right_pt = interp_boundary(x_col, y_col, x_max_val, 'right')

            plot_mask = (df_sorted["Retention time [min]"] >= x_min_val) & (df_sorted["Retention time [min]"] <= x_max_val)
            df_inner = df_sorted[plot_mask]

            parts = [p for p in [left_pt, df_inner, right_pt] if p is not None and not p.empty]
            if not parts:
                st.warning(f"{mapped_series_name}: 指定した横軸範囲 ({x_min_val:g}〜{x_max_val:g} min) にデータがないため描画していません。サイドバーで範囲を広げてください。")
                continue
            df_plot = pd.concat(parts, ignore_index=True).sort_values("Retention time [min]").reset_index(drop=True)

            x_data = df_plot["Retention time [min]"]
            y_data = df_plot["Intensity_Norm"] + settings['y_offset']

            c_min, c_max = y_data.min(), y_data.max()
            if c_min < global_y_min: global_y_min = c_min
            if c_max > global_y_max: global_y_max = c_max

            peak_x = None
            mask = (x_data >= float(x_range_min)) & (x_data <= float(x_range_max))
            if any(mask):
                max_y_idx = df_plot.loc[mask, "Intensity_Norm"].idxmax()
                peak_x = df_plot.loc[max_y_idx, "Retention time [min]"]
                peak_y = y_data.loc[max_y_idx]

            traces_to_add.append(go.Scatter(
                x=x_data,
                y=y_data,
                mode='lines',
                line_shape='spline',
                name=mapped_series_name,
                line=dict(color=settings['color'], width=line_width),
                cliponaxis=True  # 領域外（SVGエクスポート時など）をクリッピング
            ))

            if settings['peak_enable'] and peak_x is not None:
                shapes_to_add.append({
                    'x': peak_x,
                    'y': peak_y,
                    'color': settings['peak_color'],
                    'dash': settings['peak_dash']
                })

        if global_y_min == float('inf'):
            global_y_min = 0.0
            global_y_max = 1.0

        # グラフと横軸の距離をもう少し長くするため、下側に0.05の余裕を持たせる。上側には0.05の余裕を持たせる。
        y_range_pad_top = (global_y_max - global_y_min) * 0.05
        y_range_pad_bottom = (global_y_max - global_y_min) * 0.05
        if y_range_pad_top == 0:
            y_range_pad_top = 0.1
            y_range_pad_bottom = 0.02

        y_axis_min = global_y_min - y_range_pad_bottom
        y_axis_max = global_y_max + y_range_pad_top

        for trace in traces_to_add:
            fig.add_trace(trace)

        for shape in shapes_to_add:
            # ピークラインのy0はグラフ下端ではなく設定されたY軸最小値に合わせることで横軸にピッタリ付く
            fig.add_shape(
                type="line",
                x0=shape['x'], x1=shape['x'],
                y0=y_axis_min, y1=shape['y'],
                yref="y", xref="x",
                line=dict(width=peak_line_width, dash=shape['dash'], color=shape['color']),
                opacity=0.8
            )

        # 以前のUIから削除したグリッドと枠線の変数を固定値で定義
        show_grid = False
        show_border = False

        # 凡例の表示/非表示（ファイルの数が2つ以上かつ、UIのチェックがONのとき）
        show_legend_final = (len(ordered_files) >= 2) and show_legend_ui

        # セッションに保存された凡例の位置（スライダーから）を適用
        st.session_state["legend_pos_x"] = legend_x
        st.session_state["legend_pos_y"] = legend_y

        fig.update_layout(
            plot_bgcolor='white',
            paper_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=40, r=40, t=40, b=40),
            showlegend=show_legend_final,
            legend=dict(
                yanchor="top", y=legend_y,
                xanchor="right", x=legend_x,
                font=dict(size=legend_font_size, color="black", family="Arial, sans-serif"),
                bgcolor="rgba(255,255,255,0.7)" # 半透明の背景でグラフとの重なりを緩和
            )
        )

        # 凡例のテキスト自体を太文字にする場合は各traceのnameを太文字修飾する代わりに、
        # ここでtraceの名前を <b></b> で囲むことで対応（Plotly標準機能）
        for trace in fig.data:
            trace.name = f"<b>{trace.name}</b>"

        # アノテーション（テキストメモ）の描画
        for ann in annotations:
            fig.add_annotation(
                text=f"<b>{ann['text']}</b>", # アノテーションも太字
                xref="paper", yref="paper",   # グラフ領域全体を0~1と見なす相対座標系
                x=ann['x'], y=ann['y'],
                showarrow=False,
                font=dict(size=ann['font_size'], color=ann['color'])
            )

        # 横軸のメモリ配列の計算
        x_ticks = np.arange(x_range_min, x_range_max + (tick_interval/1000), tick_interval)

        # numpy.arangeで生じた浮動小数点のゴミを丸めてフォーマット (%gは不要な0を省く)
        x_tick_texts = [f"<b>{val:g}</b>" for val in x_ticks]

        fig.update_xaxes(
            range=[x_range_min, x_range_max], # 両端でぴったりクリッピングする
            tickmode='array',
            tickvals=x_ticks,
            ticktext=x_tick_texts,
            ticks='inside',
            tickcolor='black',
            tickwidth=2.5,
            ticklen=8,
            title_text="<b>Retention time [min]</b>",
            title_font=dict(size=axis_title_font_size, color='black'),
            title_standoff=12,
            tickfont=dict(size=axis_tick_font_size, color='black'),
            automargin=True,
            showline=True,
            linecolor='black',
            linewidth=3.5,
            showgrid=show_grid,
            gridwidth=1,
            gridcolor='#e0e0e0',
            mirror=show_border,
            zeroline=False
        )

        fig.update_yaxes(
            range=[y_axis_min, y_axis_max],
            showticklabels=show_yaxis,
            title_text="" if not show_yaxis else "<b>Normalized Intensity</b>",
            showline=show_border,
            linewidth=1,
            linecolor='black',
            showgrid=show_grid,
            gridwidth=1,
            gridcolor='#e0e0e0',
            mirror=show_border,
            zeroline=False
        )

        # Tracesを枠線にクリップ
        fig.update_traces(cliponaxis=True)

        # 保存用ファイル名のベースを生成
        if len(data_dict) == 1:
            series_info_base = list(data_dict.values())[0]['series_name']
        else:
            series_names_list = [v['series_name'] for v in data_dict.values()]
            series_info_base = "_".join(series_names_list[:3])
            if len(series_names_list) > 3:
                series_info_base += "_etc"

        # PNGとSVGの両方でダウンロードできるようにPlotlyのconfigを設定
        config = {
            'toImageButtonOptions': {
                'format': img_format,         # サイドバーで選択された形式
                'filename': series_info_base,
                'height': export_height,
                'width': export_width,
                'scale': 1
            },
            'edits': {
                'annotationPosition': True,
                'annotationText': False,
                'legendPosition': True       # 凡例のドラッグ移動を許可
            },
            'displaylogo': False,        # Plotlyロゴを非表示に
            'modeBarButtonsToAdd': ['drawline', 'drawopenpath', 'eraseshape'] # 任意に使えるよう少しおまけ
        }

        # Plotlyチャートを描画
        st.plotly_chart(fig, use_container_width=True, config=config)

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🖼️ コピー用画像を表示 (右クリックでコピーできます)", use_container_width=True):
            with st.spinner("画像を生成中..."):
                try:
                    # pngとして高画質(scale=3)で画像データを取得
                    img_bytes = fig.to_image(format="png", width=export_width, height=export_height, scale=3)
                    st.success("✅ 画像の生成が完了しました！下の画像を **右クリックして「画像をコピー」** を選択してください。")

                    # コンテナの幅に合わせて画像を表示
                    st.image(img_bytes, use_container_width=True)

                except Exception as e:
                    err_msg = str(e).lower()
                    if "kaleido" in err_msg or "mathjax" in err_msg:
                        st.error("⚠️ 画像の生成には 'kaleido' パッケージが必要です。ターミナルで `pip install -U kaleido` を実行してインストールしてください。")
                    else:
                        st.error(f"画像生成中にエラーが発生しました: {e}")

# プロジェクト保存用のダウンロードボタンをサイドバー最下部に配置
if data_dict:
    st.sidebar.divider()
    st.sidebar.header("📦 プロジェクトの保存")

    def create_project_file():
        # Streamlitの内部情報やアップロード履歴などは除外する
        state_to_save = {k: v for k, v in st.session_state.items()
                         if not k.startswith("FormSubmitter")
                         and k != "last_loaded_project"
                         and not k.startswith("uploaded_")
                         and not k.startswith("up_")
                         and not k.startswith("down_")
                         and not k.startswith("btn_")
                         and not k.startswith("preset_")}

        project_data = {
            'data_dict': data_dict,
            'session_state': state_to_save
        }
        return pickle.dumps(project_data)

    if len(data_dict) == 1:
        series_info = list(data_dict.values())[0]['series_name']
        dl_filename = f"{series_info}.gpc"
    else:
        # 複数ファイル時は最大3つまでの系列名繋ぎ合わせで作る
        series_names = [v['series_name'] for v in data_dict.values()]
        series_info = "_".join(series_names[:3])
        if len(series_names) > 3:
            series_info += "_etc"
        dl_filename = f"{series_info}.gpc"

    st.sidebar.download_button(
        label="📥 現在の状態を復元用ファイル(.gpc)として保存",
        data=create_project_file(),
        file_name=dl_filename,
        mime="application/octet-stream"
    )

