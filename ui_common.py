import plotly.graph_objects as go
import streamlit as st

BLUE, DARK, TEAL, RED, MUTED = "#2563eb", "#17243a", "#16a6a0", "#ef7079", "#758399"
TEAL_RET, RED_DARK = "#2f6fb0", "#c2410c"
PURPLE, ORANGE = "#a855f7", "#f6a34d"


def fmt(fig, h=315):
    """نفس الشكل بتاع الداشبورد: هوامش صغيرة وlegend تحت الرسمة."""
    fig.update_layout(margin={"l": 25, "r": 20, "t": 18, "b": 25},
                      legend={"orientation": "h", "y": -0.22},
                      colorway=[BLUE, TEAL, RED], height=h)
    return fig


def show_fig(fig, key):
    # width="stretch" في نسخ Streamlit الجديدة، وuse_container_width في القديمة
    try:
        st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key, config={"displayModeBar": False})


def chart(title, sub, fig, key, h=315):
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.caption(sub)
        show_fig(fmt(fig, h), f"plot_{key}")


def table(title, sub, frame):
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.caption(sub)
        st.dataframe(frame, hide_index=True)


def kpi(label, value):
    with st.container(border=True):
        st.metric(label, value)


def finding(big, text):
    with st.container(border=True):
        st.markdown(f"<div style='font-size:26px;font-weight:800;color:{RED}'>{big}</div>", unsafe_allow_html=True)
        st.caption(text)


def hero(title, subtitle):
    st.markdown(
        f"""<div style="background:linear-gradient(115deg,#101f3a,#1d3976 70%,#2755a1);border-radius:22px;padding:30px;margin-bottom:18px;color:white">
        <div style="font-size:12px;letter-spacing:2px;color:#bcd0ff">ANALYTICS LAB / CLASSIFICATION</div>
        <div style="font-size:34px;font-weight:800;margin:4px 0">{title}</div>
        <div style="color:#d6e1f5">{subtitle}</div></div>""",
        unsafe_allow_html=True)


def gauge(value, title, threshold):
    """عداد نسبة مئوية: الأخضر تحت الـ threshold والأحمر فوقه."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value, number={"suffix": "%", "valueformat": ".1f"}, title={"text": title},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": RED if value >= threshold else TEAL},
               "steps": [{"range": [0, threshold], "color": "rgba(22,166,160,.25)"},
                         {"range": [threshold, 100], "color": "rgba(239,112,121,.25)"}]}))
    fig.update_layout(height=270, margin={"l": 30, "r": 30, "t": 60, "b": 10})
    return fig
