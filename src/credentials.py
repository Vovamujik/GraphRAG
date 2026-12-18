"""Interactive credential prompt. No files, browser storage or command-line secrets."""

import getpass
import sys


def ask_key(action):
    if sys.platform == "darwin":
        try:
            import tkinter as tk
            from tkinter import ttk
        except ImportError:
            pass
        else:
            window = tk.Tk()
            window.title("MultiHop Search · bonsai2-27b")
            window.attributes("-topmost", True)
            frame = ttk.Frame(window, padding=22)
            frame.pack()
            ttk.Label(frame, text=action).grid(
                row=0, column=0, columnspan=2, sticky="w"
            )
            ttk.Label(
                frame, text="Скопируйте только ключ учебного шлюза. Нажмите «Вставить»."
            ).grid(row=1, column=0, columnspan=2, pady=10)
            field = ttk.Entry(frame, width=36, show="•", exportselection=False)
            field.grid(row=2, column=0, sticky="ew")
            hint = ttk.Label(frame, text="Поле пустое")
            hint.grid(row=3, column=0, sticky="w", pady=10)
            value = ""

            def check(*_):
                token = field.get().strip()
                valid = (
                    token.startswith("sk-")
                    and token.isascii()
                    and all(c.isprintable() and not c.isspace() for c in token)
                    and len(token) > 8
                )
                start.configure(state="normal" if valid else "disabled")
                hint.configure(
                    text="Ключ вставлен"
                    if valid
                    else "Проверьте формат ключа"
                    if token
                    else "Поле пустое"
                )
                return valid

            def paste(event=None):
                field.focus_set()
                field.delete(0, "end")
                field.event_generate("<<Paste>>")
                check()
                return "break"

            def submit(event=None):
                nonlocal value
                if check():
                    value = field.get().strip()
                    window.destroy()

            ttk.Button(frame, text="Вставить", command=paste).grid(
                row=2, column=1, padx=(10, 0)
            )
            start = ttk.Button(
                frame, text="Запустить", command=submit, state="disabled"
            )
            start.grid(row=3, column=1, padx=(10, 0))
            field.bind("<KeyRelease>", check)
            field.bind("<Command-v>", paste)
            window.bind("<Return>", submit)
            window.after(100, field.focus_force)
            window.mainloop()
            return value
    if not sys.stdin.isatty():
        sys.exit("Нужен терминал со скрытым вводом.")
    return getpass.getpass("Ключ учебного шлюза (ввод скрыт): ").strip()
