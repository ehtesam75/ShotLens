import plotly.express as px

DARK_LAYOUT = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                   plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#E8F2EE"),
                   margin=dict(l=20, r=20, t=55, b=25))

def bar_chart(frame, x, y, title, horizontal=False):
    fig = px.bar(frame, x=x, y=y, orientation="h" if horizontal else "v", title=title)
    fig.update_layout(**DARK_LAYOUT)
    return fig

def pitch_scatter(frame):
    hover = [c for c in ["player_name", "team_name", "competition_name", "actual_goal"] if c in frame.columns]
    fig = px.scatter(frame, x="x", y="y", color="p_goal_random_forest",
                     hover_data=hover, color_continuous_scale=["#243B35", "#34D399", "#FDE047"],
                     title="Random Forest xG — held-out test shots", opacity=.75)
    fig.add_shape(type="rect", x0=102, y0=18, x1=120, y1=62, line=dict(color="#D1FAE5", width=2))
    fig.add_shape(type="rect", x0=114, y0=30, x1=120, y1=50, line=dict(color="#D1FAE5", width=2))
    fig.add_shape(type="rect", x0=120, y0=36, x1=122, y1=44, line=dict(color="#D1FAE5", width=2))
    fig.update_xaxes(range=[0, 122], showgrid=False, zeroline=False)
    fig.update_yaxes(range=[0, 80], showgrid=False, zeroline=False, scaleanchor="x", scaleratio=1)
    fig.update_layout(**DARK_LAYOUT, height=650)
    return fig
