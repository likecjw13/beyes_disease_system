
import tkinter as tk
from tkinter import ttk, messagebox

from data import load_dataset
from bayes import estimate_network, infer


# 加载数据集并训练模型
train, test, features, labels = load_dataset()
bn = estimate_network(train, features, labels)


class DiagnosisApp:

    def __init__(self, root):

        self.root = root
        self.root.title("基于贝叶斯网络的疾病诊断系统")
        self.root.geometry("1200x800")
        self.root.minsize(900, 600)
        self.root.state("zoomed")
        self.root.configure(bg="#f0f4f8")

        self.variables = {}
        self.result_widgets = []

        # 界面配色
        self.bg = "#f0f4f8"
        self.white = "#ffffff"
        self.blue = "#2563eb"
        self.dark = "#1e3a5f"
        self.gray = "#64748b"

        style = ttk.Style()
        style.theme_use("clam")

        style.configure(
            "TLabel",
            background=self.white,
            font=("Microsoft YaHei", 11)
        )

        style.configure(
            "TRadiobutton",
            background=self.white,
            font=("Microsoft YaHei", 10)
        )

        style.configure(
            "Result.Horizontal.TProgressbar",
            troughcolor="#e2e8f0",
            background=self.blue,
            thickness=20
        )

        # ==================== 顶部标题 ====================

        header = tk.Frame(root, bg=self.dark)
        header.pack(fill="x")

        tk.Label(
            header,
            text="基于贝叶斯网络的疾病诊断系统",
            font=("Microsoft YaHei", 24, "bold"),
            fg="white",
            bg=self.dark
        ).pack(pady=(16, 5))

        tk.Label(
            header,
            text="DDXPlus 数据集  |  贝叶斯网络  |  变量消元算法",
            font=("Microsoft YaHei", 11),
            fg="#cbd5e1",
            bg=self.dark
        ).pack(pady=(0, 16))

        # ==================== 底部操作栏 ====================

        footer = tk.Frame(root, bg=self.bg)
        footer.pack(side="bottom", fill="x", pady=12)

        tk.Label(
            footer,
            text="人工智能课程实验项目，仅用于教学演示，不作为真实医疗诊断依据。",
            font=("Microsoft YaHei", 10),
            fg=self.gray,
            bg=self.bg
        ).pack(side="bottom", pady=(10, 0))

        button_frame = tk.Frame(footer, bg=self.bg)
        button_frame.pack()

        tk.Button(
            button_frame,
            text="开始诊断",
            command=self.diagnose,
            font=("Microsoft YaHei", 13, "bold"),
            bg=self.blue,
            fg="white",
            activebackground="#1d4ed8",
            activeforeground="white",
            width=14,
            height=2,
            relief="flat",
            cursor="hand2"
        ).pack(side="left", padx=8)

        tk.Button(
            button_frame,
            text="重置证据",
            command=self.reset,
            font=("Microsoft YaHei", 13),
            bg="#e2e8f0",
            fg=self.dark,
            width=12,
            height=2,
            relief="flat",
            cursor="hand2"
        ).pack(side="left", padx=8)

        tk.Button(
            button_frame,
            text="加载示例",
            command=self.load_example,
            font=("Microsoft YaHei", 13),
            bg="#e2e8f0",
            fg=self.dark,
            width=12,
            height=2,
            relief="flat",
            cursor="hand2"
        ).pack(side="left", padx=8)

        # ==================== 主体区域 ====================

        main = tk.Frame(root, bg=self.bg)
        main.pack(fill="both", expand=True, padx=20, pady=15)

        main.columnconfigure(0, weight=3)
        main.columnconfigure(1, weight=2)
        main.rowconfigure(0, weight=1)

        # ==================== 左侧症状区域 ====================

        left = tk.Frame(main, bg=self.white)
        left.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=(0, 10)
        )

        tk.Label(
            left,
            text="患者症状与相关证据",
            font=("Microsoft YaHei", 17, "bold"),
            fg=self.dark,
            bg=self.white
        ).pack(anchor="w", padx=18, pady=(15, 5))

        tk.Label(
            left,
            text="请选择每项证据的状态：有、无或未知",
            font=("Microsoft YaHei", 10),
            fg=self.gray,
            bg=self.white
        ).pack(anchor="w", padx=18, pady=(0, 10))

        # 可滚动证据区域
        container = tk.Frame(left, bg=self.white)
        container.pack(fill="both", expand=True, padx=12)

        canvas = tk.Canvas(
            container,
            bg=self.white,
            highlightthickness=0
        )
        scrollbar = ttk.Scrollbar(
            container,
            orient="vertical",
            command=canvas.yview
        )

        canvas.configure(yscrollcommand=scrollbar.set)

        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        symptom_frame = tk.Frame(canvas, bg=self.white)

        window_id = canvas.create_window(
            (0, 0),
            window=symptom_frame,
            anchor="nw"
        )

        symptom_frame.bind(
            "<Configure>",
            lambda event: canvas.configure(
                scrollregion=canvas.bbox("all")
            )
        )

        canvas.bind(
            "<Configure>",
            lambda event: canvas.itemconfigure(
                window_id, width=event.width
            )
        )

        symptom_frame.columnconfigure(0, weight=1)
        symptom_frame.columnconfigure(1, weight=1)

        # 16项证据分为两列
        for index, (key, name) in enumerate(features.items()):

            row = index % 8
            column = index // 8

            item = tk.Frame(
                symptom_frame,
                bg=self.white,
                highlightbackground="#e2e8f0",
                highlightthickness=1
            )

            item.grid(
                row=row,
                column=column,
                sticky="ew",
                padx=5,
                pady=4
            )

            tk.Label(
                item,
                text=name,
                font=("Microsoft YaHei", 11, "bold"),
                bg=self.white,
                fg=self.dark
            ).pack(anchor="w", padx=10, pady=(5, 0))

            var = tk.StringVar(value="?")
            self.variables[key] = var

            options = tk.Frame(item, bg=self.white)
            options.pack(anchor="w", padx=5, pady=(0, 5))

            for text, value in [
                ("有", "1"),
                ("无", "0"),
                ("未知", "?")
            ]:

                ttk.Radiobutton(
                    options,
                    text=text,
                    variable=var,
                    value=value
                ).pack(side="left", padx=5)

        # ==================== 右侧诊断区域 ====================

        right = tk.Frame(main, bg=self.white)
        right.grid(
            row=0,
            column=1,
            sticky="nsew",
            padx=(10, 0)
        )

        tk.Label(
            right,
            text="贝叶斯网络诊断结果",
            font=("Microsoft YaHei", 17, "bold"),
            fg=self.dark,
            bg=self.white
        ).pack(anchor="w", padx=20, pady=(15, 10))

        self.conclusion = tk.Label(
            right,
            text="等待诊断",
            font=("Microsoft YaHei", 16, "bold"),
            bg="#eff6ff",
            fg=self.blue,
            justify="center",
            wraplength=350
        )

        self.conclusion.pack(
            fill="x",
            padx=20,
            pady=(0, 10),
            ipady=12
        )

        # 五种疾病的概率进度条
        for label in labels:

            result_frame = tk.Frame(right, bg=self.white)

            result_frame.pack(
                fill="x",
                padx=20,
                pady=5
            )

            name_label = tk.Label(
                result_frame,
                text=f"{labels[label]}：--",
                font=("Microsoft YaHei", 11),
                bg=self.white,
                fg=self.dark
            )
            name_label.pack(anchor="w")

            bar = ttk.Progressbar(
                result_frame,
                maximum=100,
                style="Result.Horizontal.TProgressbar"
            )
            bar.pack(fill="x", pady=4)

            self.result_widgets.append((name_label, bar))

        # ==================== 模型信息 ====================

        info_frame = tk.Frame(right, bg="#f1f5f9")

        info_frame.pack(
            fill="x",
            padx=20,
            pady=12
        )

        tk.Label(
            info_frame,
            text="模型运行信息",
            font=("Microsoft YaHei", 12, "bold"),
            bg="#f1f5f9",
            fg=self.dark
        ).pack(anchor="w", padx=12, pady=(8, 3))

        self.info = tk.Label(
            info_frame,
            text=self.default_info(),
            font=("Microsoft YaHei", 10),
            bg="#f1f5f9",
            fg=self.gray,
            justify="left"
        )

        self.info.pack(
            anchor="w",
            padx=12,
            pady=(0, 8)
        )

    # ==================== 默认模型信息 ====================

    def default_info(self):

        return (
            f"训练病例：{len(train)} 条\n"
            f"测试病例：{len(test)} 条\n"
            f"网络节点：{len(bn)} 个\n"
            f"疾病类别：{len(labels)} 种"
        )

    # ==================== 疾病诊断 ====================

    def diagnose(self):

        evidence = {
            key: int(var.get())
            for key, var in self.variables.items()
            if var.get() != "?"
        }

        if not evidence:

            messagebox.showwarning(
                "提示",
                "请至少选择一项已知证据！"
            )

            return

        try:

            posterior, z, trace = infer(
                bn,
                "Disease",
                evidence
            )

            best_label, best_probability = posterior[0]

            self.conclusion.config(
                text=(
                    f"模型首选疾病：{labels[best_label]}\n"
                    f"后验概率：{best_probability:.2%}"
                )
            )

            for (label, probability), (widget, bar) in zip(
                posterior,
                self.result_widgets
            ):

                widget.config(
                    text=f"{labels[label]}：{probability:.2%}"
                )

                bar["value"] = probability * 100

            self.info.config(
                text=(
                    f"训练病例：{len(train)} 条\n"
                    f"测试病例：{len(test)} 条\n"
                    f"网络节点：{len(bn)} 个\n"
                    f"已知证据：{len(evidence)} 项\n"
                    f"变量消元次数：{len(trace)} 次\n"
                    f"概率总和：{sum(p for _, p in posterior):.4f}\n"
                    f"归一化分母：{z:.8g}"
                )
            )

        except Exception as error:

            messagebox.showerror(
                "运行错误",
                str(error)
            )

    # ==================== 重置功能 ====================

    def reset(self):

        for var in self.variables.values():
            var.set("?")

        self.conclusion.config(text="等待诊断")

        for label, (widget, bar) in zip(
            labels,
            self.result_widgets
        ):

            widget.config(text=f"{labels[label]}：--")
            bar["value"] = 0

        self.info.config(text=self.default_info())

    # ==================== 加载示例 ====================

    def load_example(self):

        self.reset()

        self.variables["E_201"].set("1")
        self.variables["E_123"].set("0")

        self.diagnose()


# ==================== 程序入口 ====================

if __name__ == "__main__":

    root = tk.Tk()
    app = DiagnosisApp(root)
    root.mainloop()
