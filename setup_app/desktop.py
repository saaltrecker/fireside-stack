"""A local fallback when the operator's assistant cannot run tools."""
import argparse
import ctypes
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .runtime import SetupError


def reveal(path):
    directory = os.path.dirname(path)
    if os.name == "nt":
        os.startfile(directory)
    else:
        try:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", directory])
        except OSError:
            messagebox.showinfo("Package location", directory)


def show(command):
    if os.name == "nt":
        k = ctypes.windll.kernel32
        if k.GetConsoleProcessList((ctypes.c_ulong * 2)(), 2) == 1:
            ctypes.windll.user32.ShowWindow(k.GetConsoleWindow(), 0)
    window = tk.Tk()
    font = {"win32": "Segoe UI", "darwin": "Helvetica Neue"}.get(sys.platform, "DejaVu Sans")
    window.title("Fireside  ·  Local AI")
    window.configure(bg="#f7f4ed")
    window.resizable(False, False)
    ink, sub, warm = "#153931", "#46645a", "#b7391b"
    panel = tk.Frame(window, bg="#f7f4ed", padx=35, pady=28)
    panel.pack(fill="both", expand=True)

    def label(text, size, colour, weight="normal"):
        item = tk.Label(panel, text=text, font=(font, size, weight), fg=colour,
                        bg="#f7f4ed", justify="left", wraplength=500, anchor="w")
        item.pack(fill="x", pady=4)
        return item

    label("●   F I R E S I D E", 10, warm, "bold")
    heading = label("Bring local AI to your app", 21, ink, "bold")
    body = label("Ask your assistant to set up Fireside for the app you use. "
                 "Or select an installed app here to check what’s possible.", 12, sub)
    body.configure(height=8)
    progress = ttk.Progressbar(panel, mode="indeterminate")
    progress.pack(fill="x", pady=10)
    controls = tk.Frame(panel, bg="#f7f4ed")
    controls.pack(fill="x")
    label("Your settings stay on this computer.", 10, sub)
    replies = queue.Queue()
    pending = False
    directory = ""
    approval = ""

    def button(title, fn, main):
        return tk.Button(controls, text=title, command=fn, relief="flat", bd=0, cursor="hand2",
                         bg=ink if main else "#e5e9df", fg="white" if main else ink,
                         font=(font, 11, "bold"), padx=18, pady=10)

    def choose():
        nonlocal directory
        selection = filedialog.askdirectory(title="Choose the installed app’s folder", mustexist=True)
        if selection:
            directory = selection
            work("plan")

    def undo():
        if messagebox.askyesno("Undo connection", "Restore the previous settings and stop Fireside?"):
            work("undo")

    def offer(text, fn, alt="Choose another app", other=choose):
        primary.configure(text=text, command=fn, state="normal")
        secondary.configure(text=alt, command=other, state="normal")

    def work(action):
        nonlocal pending
        pending = True
        primary.configure(state="disabled")
        secondary.configure(state="disabled")
        heading.configure(text={"install": "Setting up Fireside", "undo": "Restoring your settings"}.get(
            action, "Checking your app"))
        body.configure(text="This can take a few minutes on first use. Leave this window open.")
        progress.start(15)
        args = argparse.Namespace(action=action, application=directory, approve=approval)

        def run():
            try:
                replies.put(command(args))
            except Exception as exc:
                replies.put({"error": str(exc) if isinstance(exc, SetupError) else
                             "I couldn’t finish the check. Ask your assistant to inspect the installed app."})

        threading.Thread(target=run, daemon=True).start()
        window.after(100, finish)

    def finish():
        nonlocal pending, approval
        if replies.empty():
            window.after(100, finish)
            return
        result = replies.get()
        pending = False
        progress.stop()
        if "error" in result:
            heading.configure(text="I need a little more information")
            body.configure(text=result["error"])
            offer("Choose app", choose, "Close", window.destroy)
        elif result.get("action"):
            approval = result["approval"]
            heading.configure(text="Ready to connect" if "download_mb" in result else "This app runs on a server")
            details = result["summary"]
            if result.get("download_mb"):
                details += f" Download about {result['download_mb']} MB from GitHub or Hugging Face."
            elif "download_mb" in result:
                details += " Verified files are already on this computer. No download needed."
            body.configure(text=details)
            offer("Install & test" if "download_mb" in result else "Prepare setup", lambda: work("install"))
        elif "prepared" in result:
            heading.configure(text="Server package ready")
            body.configure(text="Give your assistant access to the app’s server and this package. The app is unchanged.")
            offer("Show package", lambda: reveal(result["prepared"]))
        elif result.get("restored"):
            heading.configure(text="Settings restored")
            body.configure(text=result["next_step"])
            offer("Done", window.destroy)
        else:
            ready = result["gateway_ready"]
            heading.configure(text=("Local service is running" if ready else "Local AI is stopped"))
            body.configure(text=(result["next_step"] if ready else "Start Fireside again to use the local model."))
            offer("Check again" if ready else "Start", lambda: work("status" if ready else "start"), "Undo", undo)

    primary = button("Choose app", choose, True)
    primary.pack(side="left", padx=(0, 10))
    secondary = button("Close", window.destroy, False)
    secondary.pack(side="left")
    window.protocol("WM_DELETE_WINDOW", lambda: None if pending else window.destroy())
    window.mainloop()
