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
from .preflight import guidance


def reveal(path):
    directory = os.path.dirname(path)
    if os.name == "nt":
        os.startfile(directory)
    else:
        try:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", directory])
        except OSError:
            messagebox.showinfo("Package location", directory)


def computer_details(computer):
    """Keep the measurements available without making people interpret them."""
    def value(key):
        return "unknown" if computer.get(key) is None else str(computer[key])

    def capacity(name, available):
        return f"{value(available)} GiB free, {value(name + '_required_gib')} GiB needed"

    return "\n".join([
        f"System     {value('os')} · {value('arch')} · {value('cpu_threads')} CPU threads",
        f"Memory    {capacity('ram', 'ram_available_gib')} ({value('ram_total_gib')} GiB total)",
        f"Storage    {capacity('disk', 'disk_free_gib')}",
        f"Power       {value('power').replace('_', ' ')}",
        f"Download    {value('download_mb')} MB",
        f"Model       {value('model')}",
        *computer.get("issues", []),
    ])


def show(command):
    if os.name == "nt":
        k = ctypes.windll.kernel32
        if k.GetConsoleProcessList((ctypes.c_ulong * 2)(), 2) == 1:
            ctypes.windll.user32.ShowWindow(k.GetConsoleWindow(), 0)
    window = tk.Tk()
    font = {"win32": "Segoe UI", "darwin": "Helvetica Neue"}.get(sys.platform, "DejaVu Sans")
    window.title("Fireside  ·  Local AI")
    window.configure(bg="#f7f4ed")
    window.resizable(True, True)
    ink, sub, warm = "#1c1917", "#57534e", "#9a3412"
    panel = tk.Frame(window, bg="#f7f4ed", padx=35, pady=28)
    panel.pack(fill="both", expand=True)

    def label(text, size, colour, weight="normal"):
        item = tk.Label(panel, text=text, font=(font, size, weight), fg=colour,
                        bg="#f7f4ed", justify="left", wraplength=500, anchor="w")
        item.pack(fill="x", pady=4)
        return item

    label("Fireside", 15, warm, "bold")
    heading = label("Ask your assistant", 21, ink, "bold")
    request = ("Can we use Fireside with our participation site? Check the computer "
               "that runs it. Tell me where the text would go and ask before making changes.")
    body = label(f"Paste this in the chat you use to manage your site.\n\n“{request}”", 13, sub)
    progress = ttk.Progressbar(panel, mode="indeterminate")
    progress.pack(fill="x", pady=10)
    controls = tk.Frame(panel, bg="#f7f4ed")
    controls.pack(fill="x")
    help_text = label("Only use local setup if the app runs on this computer.", 11, sub)
    replies = queue.Queue()
    pending = False
    directory = ""
    approval = ""

    def button(title, fn, main):
        return tk.Button(controls, text=title, command=fn, relief="flat", bd=0, cursor="hand2",
                         bg=ink if main else "#e7e5e4", fg="white" if main else ink,
                         font=(font, 11, "bold"), padx=18, pady=10)

    def choose():
        nonlocal directory
        selection = filedialog.askdirectory(title="Choose the installed app’s folder", mustexist=True)
        if selection:
            help_text.configure(text="No changes will be made during the check.")
            directory = selection
            work("plan")

    def copy_request():
        window.clipboard_clear()
        window.clipboard_append(request)
        primary.configure(text="Copied")
        help_text.configure(text="Paste the question into your assistant’s chat. Your site is unchanged.")

    def undo():
        if messagebox.askyesno("Undo connection", "Restore the previous settings and stop Fireside?"):
            work("undo")

    def offer(text, fn, alt="Choose another app", other=choose):
        primary.configure(text=text, command=fn, state="normal")
        secondary.configure(text=alt, command=other, state="normal")

    def show_details(text):
        detail.configure(command=lambda: messagebox.showinfo("Setup details", text, parent=window))
        detail.pack(side="left", padx=(10, 0))

    def work(action):
        nonlocal pending
        pending = True
        detail.pack_forget()
        help_text.configure(text="No changes will be made during the check." if action == "plan" else "")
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
            body.configure(text="I couldn't finish this step. Ask the person who manages the site to check its settings.")
            help_text.configure(text="You can show the details to the person helping you.")
            show_details(result["error"])
            offer("Choose app", choose, "Close", window.destroy)
        elif result.get("action"):
            approval = result["approval"]
            computer = result.get("computer")
            if computer:
                show_details(computer_details(computer))
            if computer and not computer["ready"]:
                heading.configure(text="Setup is paused")
                body.configure(text=guidance(computer))
                help_text.configure(text="Your settings are unchanged.")
                offer("Check again", lambda: work("plan"), "Close", window.destroy)
                return
            heading.configure(text="There’s enough memory and space" if computer else "Check where the site runs")
            details = result["summary"]
            if result.get("download_mb"):
                details += f" I’ll need to download about {result['download_mb']} MB."
            elif "download_mb" in result:
                details += " The files are already here. No download needed."
            if computer:
                details += " The site may need to restart. Keep this computer on while the site uses Fireside."
            body.configure(text=details)
            help_text.configure(text="You can restore your previous settings with Undo." if computer else
                                "Preparing instructions will leave the site unchanged.")
            offer("Connect" if "download_mb" in result else "Prepare setup", lambda: work("install"))
        elif "prepared" in result:
            heading.configure(text="Server package ready")
            body.configure(text="Give these instructions to the person who runs your site. Your site is unchanged.")
            help_text.configure(text="They can check the computer that runs your site.")
            offer("Show package", lambda: reveal(result["prepared"]))
        elif result.get("restored"):
            heading.configure(text="Settings restored")
            body.configure(text=result["next_step"])
            help_text.configure(text="Fireside is off for this site.")
            offer("Done", window.destroy)
        else:
            ready = result["gateway_ready"]
            if not result.get("configuration_unchanged", True):
                heading.configure(text="The site’s settings changed")
                body.configure(text="I kept your changes. Ask the person who manages the site to check the settings.")
                help_text.configure(text="The previous settings are still saved.")
                offer("Check again", lambda: work("status"), "Close", window.destroy)
                return
            heading.configure(text=("Fireside is running" if ready else "Fireside is stopped"))
            body.configure(text=(result["next_step"] if ready else "Start Fireside to use AI on this computer."))
            help_text.configure(text="Undo restores the settings saved before setup.")
            offer("Check again" if ready else "Start", lambda: work("status" if ready else "start"), "Undo", undo)

    primary = button("Copy question", copy_request, True)
    primary.pack(side="left", padx=(0, 10))
    secondary = button("Local setup", choose, False)
    secondary.pack(side="left")
    detail = button("Show details", None, False)
    window.protocol("WM_DELETE_WINDOW", lambda: None if pending else window.destroy())
    window.update_idletasks()
    window.minsize(window.winfo_reqwidth(), window.winfo_reqheight())
    window.mainloop()
