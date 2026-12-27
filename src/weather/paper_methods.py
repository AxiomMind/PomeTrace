"""Result-free figures for the Task 2 paper. No data files are read."""
from pathlib import Path

from matplotlib.patches import Rectangle, FancyArrowPatch

from .extra_plots import setup, plt, BLUE, GOLD, INK, LIGHT, MUTED


def axis(height):
    fig = plt.figure(figsize=(9.2,height))
    a = fig.add_axes([0,0,1,1], xlim=(0,100), ylim=(0,100))
    a.set_axis_off()
    return fig, a


def save(fig, path):
    for ext in (".png",".svg"):
        fig.savefig(path.with_suffix(ext), dpi=300, facecolor="white",
                    metadata={"Date":None} if ext == ".svg" else None)
    plt.close(fig)


def timing():
    fig, ax = axis(3.05)
    start, dx = 20., 5.66
    cut = start+10*dx
    ax.text(.6,91,"采集周次",color=INK,size=13,weight="bold",va="center")
    for i in range(1,15):
        ax.text(start+(i-.5)*dx,91,str(i),ha="center",va="center",weight="bold",
                size=13,color=INK if i<=10 else GOLD)
    rows = (("首轮事后分析",1,14,"#425f76"),("样本稳定性比较",1,10,BLUE),
            ("预测输入",8,10,BLUE),("预测目标",11,14,GOLD))
    for j,(title,lo,hi,color) in enumerate(rows):
        y = 75-16*j
        ax.text(.6,y,title,color=INK,size=13,va="center")
        for i in range(1,15):
            x = start + (i-1)*dx + .32
            inside = lo<=i<=hi
            ax.add_patch(Rectangle((x,y-5.5),dx-.64,11,lw=0,
                                   facecolor=color if inside else "#eef2f4"))
    ax.plot([cut]*2,[18,85],color=GOLD,lw=1.4,ls=(0,(3,2)))
    ax.text(.6,6.8,"横向色块表示所用周次。灰格不参与该行分析。",size=11.8,va="center",color=MUTED)
    ax.text(cut,6.8,"第 10 周末锁定预测输入",color=GOLD,weight="bold",size=12,va="center",ha="center")
    return fig


def arms():
    fig, ax = axis(3.45)
    def label(x,y,text,**kwargs):
        ax.text(x,y,text,ha="center",va="center",**kwargs)

    def box(x,y,cn,code,color):
        ax.add_patch(Rectangle((x-9.7,y-12),19.4,24,facecolor="white",lw=1.2,edgecolor=color))
        label(x,y+4.1,cn,color=color,size=13,weight="bold")
        label(x,y-5.0,code,color=MUTED,size=11.4,fontfamily="DejaVu Sans")

    def arrow(x,y,z,w):
        ax.add_patch(FancyArrowPatch((x,y),(z,w),arrowstyle="-|>",mutation_scale=14,
                                     color=MUTED,shrinkA=0,shrinkB=0,lw=1.25))

    for x,s in ((29,"无气象"),(58,"原始气象"),(88,"同周打乱气象")):
        label(x,91,s,color=INK,size=13.2,weight="bold")
    for y in (70,32):
        ax.plot([.3,98.9],[y-17,y-17],lw=.8,color=LIGHT)
    label(8.5,70,"视觉与周次",size=12.7,color=INK)
    label(8.5,32,"另加残差和\n划痕监督",size=12.4,color=INK,linespacing=1.35)
    box(29,70,"基线","calendar",INK)
    box(58,70,"气象模型","weather",BLUE)
    box(88,70,"置换对照","weather_shuffle",GOLD)
    box(29,32,"缺陷模型","defects",INK)
    box(58,32,"完整模型","full",BLUE)
    arrow(39.6,70,47.4,70)
    arrow(39.6,32,47.4,32)
    arrow(77.4,70,68.6,70)
    label(43.5,75.7,"Δ₀",size=13,color=INK,fontfamily="DejaVu Sans")
    label(43.5,37.7,"Δ₁",size=13,color=INK,fontfamily="DejaVu Sans")
    label(73,76.5,"周内",size=11.3,color=GOLD)
    label(85.7,32,"比较两个增益的差值\n检验增益是否随分支变化",size=11.7,color=MUTED,linespacing=1.5)
    label(50,6.1,"箭头指向被比较的模型。各组使用相同树折、果周、目标掩码、种子和训练预算。",
          size=11.8,color=MUTED)
    return fig


def make(dest):
    setup()
    plt.rcParams.update({"svg.hashsalt":"C3-methods","svg.fonttype":"path"})
    dest.mkdir(exist_ok=True,parents=True)
    save(timing(),dest/"time-windows")
    save(arms(),dest/"weather-contrasts")


if __name__=="__main__":
    make(Path("local/task2-methods"))
