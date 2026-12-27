"""Sampler MIDI sencillo.

Instalar:   pip install numpy sounddevice av mido python-rtmidi
Ejecutar:   python sampler.py
"""
import json
import os
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import av
import mido
import numpy as np
import sounddevice as sd

NOTAS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
TECLAS = ["z", "s", "x", "d", "c", "v", "g", "b", "h", "n", "j", "m", "comma"]


def nombre(n):
    return f"{NOTAS[n % 12]}{n // 12 - 1} ({n})"


def cargar_audio(ruta, sr):
    """Decodifica cualquier formato de ffmpeg a float32 estéreo a la frecuencia sr."""
    trozos = []
    resampler = av.AudioResampler(format="fltp", layout="stereo", rate=sr)
    with av.open(ruta) as cont:
        for frame in cont.decode(audio=0):
            trozos += [f.to_ndarray() for f in resampler.resample(frame)]
        trozos += [f.to_ndarray() for f in resampler.resample(None)]
    if not trozos:
        raise ValueError("El archivo no tiene audio")
    return np.concatenate(trozos, axis=1).T.astype(np.float32)


class Sample:
    CAMPOS = ("ruta", "raiz", "bajo", "alto", "vol", "ataque", "release", "bucle", "entero")

    def __init__(self, ruta, data, raiz=60, bajo=0, alto=127, vol=0.8,
                 ataque=0.005, release=0.15, bucle=False, entero=False):
        self.ruta, self.data = ruta, data
        self.raiz, self.bajo, self.alto = raiz, bajo, alto
        self.vol, self.ataque, self.release = vol, ataque, release
        self.bucle, self.entero = bucle, entero  # entero = suena hasta el final

    def es_pad(self):
        return self.bajo == self.alto


class Voz:
    def __init__(self, s, nota, vel):
        self.s, self.nota = s, nota
        self.ratio = 2 ** ((nota - s.raiz) / 12)
        self.gan = (vel / 127) ** 1.5
        self.t = 0.0      # avanza siempre a velocidad 1: fija la duración
        self.p = 0.0      # lectura del grano que entra
        self.q = 0.0      # lectura del grano que sale
        self.k = 0        # muestras ya hechas del grano actual
        self.env = 0.0
        self.soltando = False
        self.pedal = False  # soltada pero aguantada por el pedal
        self.muerta = False
        self.caida = 0.0

    def soltar(self, sr, rapido=False):
        if not self.soltando:
            self.soltando = True
            dur = 0.005 if rapido else max(self.s.release, 0.005)
            self.caida = max(self.env, 0.001) / (dur * sr)


class Motor:
    MAX_VOCES = 48

    def __init__(self):
        self.lock = threading.Lock()
        self.samples, self.voces = [], []
        self.sr, self.stream = 44100, None
        self.master, self.bend, self.sustain = 0.8, 1.0, False

    def abrir(self, dispositivo=None):
        if self.stream:
            self.stream.close()
            self.stream = None
        info = sd.query_devices(dispositivo, "output")
        self.sr = int(info["default_samplerate"])
        self.stream = sd.OutputStream(device=dispositivo, samplerate=self.sr, channels=2,
                                      dtype="float32", latency="low", callback=self.callback)
        self.stream.start()

    def note_on(self, nota, vel):
        with self.lock:
            # Los pads mandan sobre los instrumentos en su nota
            validos = [s for s in self.samples if s.bajo <= nota <= s.alto]
            pads = [s for s in validos if s.es_pad()]
            for s in pads or validos:
                for v in self.voces:
                    if v.s is s and v.nota == nota:
                        v.soltar(self.sr, rapido=True)
                self.voces.append(Voz(s, nota, vel))
            del self.voces[:-self.MAX_VOCES]

    def note_off(self, nota):
        with self.lock:
            for v in self.voces:
                if v.nota == nota and not v.s.entero:
                    if self.sustain:
                        v.pedal = True
                    else:
                        v.soltar(self.sr)

    def pedal(self, pisado):
        with self.lock:
            self.sustain = pisado
            if not pisado:
                for v in self.voces:
                    if v.pedal:
                        v.soltar(self.sr)

    def panico(self):
        with self.lock:
            self.voces.clear()
            self.sustain, self.bend = False, 1.0

    def callback(self, salida, n, tiempo, estado):
        mezcla = np.zeros((n, 2), np.float32)
        with self.lock:
            for v in self.voces:
                self.render(v, mezcla, n)
            self.voces = [v for v in self.voces if not v.muerta]
        salida[:] = np.clip(mezcla * self.master, -1, 1)

    @staticmethod
    def leer(data, pos, bucle):
        largo = len(data)
        i = np.floor(pos).astype(np.int64)
        frac = (pos - i).astype(np.float32)[:, None]
        if bucle:
            return data[i % largo] * (1 - frac) + data[(i + 1) % largo] * frac
        dentro = ((i >= 0) & (i < largo - 1))[:, None]
        i = np.clip(i, 0, max(largo - 2, 0))
        return (data[i] * (1 - frac) + data[np.minimum(i + 1, largo - 1)] * frac) * dentro

    def encajar(self, data, objetivo, cerca, bucle):
        """Busca junto a 'cerca' el trozo más parecido a cómo seguía el grano anterior (WSOLA)."""
        largo = len(data)
        margen, ancho = int(self.sr * 0.012), int(self.sr * 0.012)
        ref = np.arange(ancho) + int(round(objetivo))
        zona = np.arange(-margen, margen + ancho) + int(round(cerca))
        if bucle:
            ref, zona = ref % largo, zona % largo
        else:
            ref, zona = np.clip(ref, 0, largo - 1), np.clip(zona, 0, largo - 1)
        a = data[ref].sum(axis=1)
        b = data[zona].sum(axis=1)
        corr = np.correlate(b, a, "valid")
        energia = np.convolve(b * b, np.ones(ancho, np.float32), "valid")
        nota = corr / np.sqrt(energia + 1e-9)
        mejor = int(np.argmax(nota))
        if nota[mejor] <= nota[margen] + 1e-4:
            mejor = margen
        return cerca + mejor - margen

    def render(self, v, mezcla, n):
        s, data = v.s, v.s.data
        largo = len(data)
        paso = v.ratio * self.bend
        salto = int(self.sr * 0.025)  # medio grano
        m = n
        if not s.bucle:
            quedan = int(np.ceil(largo - v.t))
            if quedan <= n:
                m = max(quedan, 0)
                v.muerta = True
        if not m:
            return
        audio = np.empty((m, 2), np.float32)
        hecho = 0
        while hecho < m:
            if v.k >= salto:
                v.q = v.p
                v.p = self.encajar(data, v.q, v.t, s.bucle)
                v.k = 0
            c = min(salto - v.k, m - hecho)
            avance = paso * np.arange(c)
            w = (0.5 - 0.5 * np.cos(np.pi * np.arange(v.k, v.k + c) / salto)).astype(np.float32)[:, None]
            audio[hecho:hecho + c] = (self.leer(data, v.p + avance, s.bucle) * w
                                      + self.leer(data, v.q + avance, s.bucle) * (1 - w))
            v.p += paso * c
            v.q += paso * c
            v.t += c
            v.k += c
            hecho += c
        rampa = np.arange(1, m + 1, dtype=np.float32)
        if v.soltando:
            env = np.maximum(v.env - v.caida * rampa, 0)
            if env[-1] <= 0:
                v.muerta = True
        else:
            env = np.minimum(v.env + rampa / (max(s.ataque, 0.001) * self.sr), 1)
        v.env = float(env[-1])
        mezcla[:m] += audio * env[:, None] * (v.gan * s.vol)


class App:
    def __init__(self, root):
        self.root = root
        self.motor = Motor()
        self.eventos = queue.Queue()  # MIDI llega en otro hilo
        self.puerto = None
        self.pulsadas, self.pendientes = {}, {}
        self.aprender = False
        self.cargando_editor = False
        root.title("Sampler MIDI")
        root.protocol("WM_DELETE_WINDOW", self.cerrar)
        self.crear_ui()
        try:
            self.motor.abrir()
        except Exception as e:
            messagebox.showerror("Audio", str(e))
        self.refrescar_midi()
        self.sondear()

    # ---------- interfaz ----------
    def crear_ui(self):
        arriba = ttk.Frame(self.root, padding=6)
        arriba.pack(fill="x")
        ttk.Label(arriba, text="Entrada MIDI").grid(row=0, column=0, sticky="w")
        self.cb_midi = ttk.Combobox(arriba, state="readonly", width=45)
        self.cb_midi.grid(row=0, column=1, padx=4)
        self.cb_midi.bind("<<ComboboxSelected>>", lambda e: self.abrir_midi())
        ttk.Button(arriba, text="Refrescar", command=self.refrescar_midi).grid(row=0, column=2)

        ttk.Label(arriba, text="Salida audio").grid(row=1, column=0, sticky="w")
        apis = sd.query_hostapis()
        self.salidas = {"Por defecto": None}
        for i, d in enumerate(sd.query_devices()):
            if d["max_output_channels"] >= 2:
                self.salidas[f"{i}: {d['name']} [{apis[d['hostapi']]['name']}]"] = i
        self.cb_audio = ttk.Combobox(arriba, state="readonly", width=45, values=list(self.salidas))
        self.cb_audio.set("Por defecto")
        self.cb_audio.grid(row=1, column=1, padx=4)
        self.cb_audio.bind("<<ComboboxSelected>>", lambda e: self.cambiar_audio())
        ttk.Button(arriba, text="Pánico", command=self.motor.panico).grid(row=1, column=2)

        botones = ttk.Frame(self.root, padding=6)
        botones.pack(fill="x")
        for texto, cmd in (("Cargar sonidos", self.cargar), ("Quitar", self.quitar),
                           ("Guardar kit", self.guardar), ("Abrir kit", self.abrir_kit)):
            ttk.Button(botones, text=texto, command=cmd).pack(side="left", padx=2)

        self.tabla = ttk.Treeview(self.root, columns=("archivo", "raiz", "rango"),
                                  show="headings", height=9, selectmode="browse")
        for col, titulo, ancho in (("archivo", "Sonido", 260), ("raiz", "Nota raíz", 90),
                                   ("rango", "Rango", 180)):
            self.tabla.heading(col, text=titulo)
            self.tabla.column(col, width=ancho)
        self.tabla.pack(fill="both", expand=True, padx=6)
        self.tabla.bind("<<TreeviewSelect>>", lambda e: self.mostrar())

        ed = ttk.LabelFrame(self.root, text="Sonido seleccionado", padding=6)
        ed.pack(fill="x", padx=6, pady=6)
        self.vars = {}
        for fila, (clave, texto, tipo, mn, mx, res) in enumerate((
                ("raiz", "Nota raíz", tk.IntVar, 0, 127, 1),
                ("bajo", "Nota más baja", tk.IntVar, 0, 127, 1),
                ("alto", "Nota más alta", tk.IntVar, 0, 127, 1),
                ("vol", "Volumen", tk.DoubleVar, 0, 1.5, 0.01),
                ("ataque", "Ataque (s)", tk.DoubleVar, 0, 2, 0.005),
                ("release", "Release (s)", tk.DoubleVar, 0, 4, 0.01))):
            self.vars[clave] = var = tipo()
            ttk.Label(ed, text=texto).grid(row=fila, column=0, sticky="w")
            tk.Scale(ed, variable=var, from_=mn, to=mx, resolution=res, orient="horizontal",
                     length=360, command=lambda _v, c=clave: self.aplicar(c)
                     ).grid(row=fila, column=1, columnspan=3)
        for col, (clave, texto) in enumerate((("bucle", "Bucle"), ("entero", "Sonar entero"))):
            self.vars[clave] = var = tk.BooleanVar()
            ttk.Checkbutton(ed, text=texto, variable=var,
                            command=lambda c=clave: self.aplicar(c)).grid(row=6, column=col)
        self.bt_aprender = ttk.Button(ed, text="Aprender raíz", command=self.modo_aprender)
        self.bt_aprender.grid(row=6, column=2)
        ttk.Button(ed, text="Todo el teclado", command=lambda: self.rango(False)).grid(row=7, column=0)
        ttk.Button(ed, text="Solo una tecla (pad)", command=lambda: self.rango(True)).grid(row=7, column=1)

        abajo = ttk.Frame(self.root, padding=6)
        abajo.pack(fill="x")
        ttk.Label(abajo, text="Master").pack(side="left")
        m = tk.DoubleVar(value=0.8)
        ttk.Scale(abajo, variable=m, from_=0, to=1,
                  command=lambda v: setattr(self.motor, "master", float(v))).pack(side="left", padx=4)
        self.estado = ttk.Label(abajo, text="Teclado del PC: Z S X D C ... (desde C4)")
        self.estado.pack(side="left", padx=8)

        self.root.bind("<KeyPress>", self.tecla_abajo)
        self.root.bind("<KeyRelease>", self.tecla_arriba)

    def actual(self):
        sel = self.tabla.selection()
        return self.motor.samples[self.tabla.index(sel[0])] if sel else None

    def pintar(self, seleccionar=None):
        self.tabla.delete(*self.tabla.get_children())
        for s in self.motor.samples:
            self.tabla.insert("", "end", values=self.fila(s))
        hijos = self.tabla.get_children()
        if hijos:
            self.tabla.selection_set(hijos[seleccionar if seleccionar is not None else 0])

    def fila(self, s):
        rango = "pad" if s.es_pad() else f"{nombre(s.bajo)} a {nombre(s.alto)}"
        return (os.path.basename(s.ruta), nombre(s.raiz), rango)

    def mostrar(self):
        s = self.actual()
        if s:
            self.cargando_editor = True
            for c, var in self.vars.items():
                var.set(getattr(s, c))
            self.root.update_idletasks()
            self.cargando_editor = False

    def aplicar(self, clave):
        s = self.actual()
        if s and not self.cargando_editor:
            setattr(s, clave, self.vars[clave].get())
            self.tabla.item(self.tabla.selection()[0], values=self.fila(s))

    def rango(self, pad):
        s = self.actual()
        if s:
            s.bajo, s.alto = (s.raiz, s.raiz) if pad else (0, 127)
            s.entero = pad
            self.mostrar()
            self.tabla.item(self.tabla.selection()[0], values=self.fila(s))

    def modo_aprender(self):
        if self.actual():
            self.aprender = True
            self.bt_aprender.config(text="Toca una nota...")

    # ---------- archivos ----------
    def cargar(self):
        rutas = filedialog.askopenfilenames(filetypes=[
            ("Audio", "*.wav *.mp3 *.flac *.m4a *.ogg *.opus *.aac *.aiff *.aif *.wma"),
            ("Todos", "*.*")])
        varios = len(rutas) > 1
        fallos = []
        for ruta in rutas:
            try:
                s = Sample(ruta, cargar_audio(ruta, self.motor.sr))
            except Exception as e:
                fallos.append(f"{os.path.basename(ruta)}: {e}")
                continue
            # El primero va a todo el teclado; el resto, a pads desde C2
            if varios or self.motor.samples:
                usadas = {x.raiz for x in self.motor.samples if x.es_pad()}
                libre = next((n for n in range(36, 128) if n not in usadas), 36)
                s.raiz = s.bajo = s.alto = libre
                s.entero = True
            with self.motor.lock:
                self.motor.samples.append(s)
        if rutas:
            self.pintar(len(self.motor.samples) - 1 if self.motor.samples else None)
        if fallos:
            messagebox.showwarning("No se pudo cargar", "\n".join(fallos))

    def quitar(self):
        s = self.actual()
        if s:
            self.motor.panico()
            with self.motor.lock:
                self.motor.samples.remove(s)
            self.pintar()

    def guardar(self):
        ruta = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("Kit", "*.json")])
        if ruta:
            with open(ruta, "w", encoding="utf-8") as f:
                json.dump([{c: getattr(s, c) for c in Sample.CAMPOS} for s in self.motor.samples],
                          f, indent=2)

    def abrir_kit(self):
        ruta = filedialog.askopenfilename(filetypes=[("Kit", "*.json")])
        if not ruta:
            return
        try:
            with open(ruta, encoding="utf-8") as f:
                datos = json.load(f)
            nuevos = [Sample(data=cargar_audio(d["ruta"], self.motor.sr), **d) for d in datos]
        except Exception as e:
            messagebox.showerror("Kit", str(e))
            return
        self.motor.panico()
        with self.motor.lock:
            self.motor.samples = nuevos
        self.pintar()

    # ---------- audio y MIDI ----------
    def cambiar_audio(self):
        self.motor.panico()
        try:
            self.motor.abrir(self.salidas[self.cb_audio.get()])
            for s in self.motor.samples:  # la frecuencia puede haber cambiado
                s.data = cargar_audio(s.ruta, self.motor.sr)
        except Exception as e:
            messagebox.showerror("Audio", str(e))

    def refrescar_midi(self):
        try:
            puertos = mido.get_input_names()
        except Exception as e:
            self.estado.config(text=f"MIDI no disponible: {e}")
            return
        self.cb_midi.config(values=puertos)
        reales = [p for p in puertos if "through" not in p.lower()]
        self.cb_midi.set(reales[0] if reales else "")
        self.abrir_midi()

    def abrir_midi(self):
        if self.puerto:
            self.puerto.close()
            self.puerto = None
        self.motor.panico()
        if self.cb_midi.get():
            try:
                self.puerto = mido.open_input(self.cb_midi.get(), callback=self.midi)
            except Exception as e:
                messagebox.showerror("MIDI", f"{e}\n\n¿Lo tiene abierto otro programa?")

    def midi(self, msg):
        if msg.type == "note_on" and msg.velocity > 0:
            if self.aprender:
                self.eventos.put(msg.note)
            else:
                self.motor.note_on(msg.note, msg.velocity)
        elif msg.type in ("note_off", "note_on"):
            self.motor.note_off(msg.note)
        elif msg.type == "control_change":
            if msg.control == 64:
                self.motor.pedal(msg.value >= 64)
            elif msg.control in (120, 123):
                self.motor.panico()
        elif msg.type == "pitchwheel":
            self.motor.bend = 2 ** (msg.pitch / 8192 * 2 / 12)

    def sondear(self):
        while not self.eventos.empty():
            self.aprendida(self.eventos.get())
        self.root.after(30, self.sondear)

    def aprendida(self, nota):
        self.aprender = False
        self.bt_aprender.config(text="Aprender raíz")
        s = self.actual()
        if s:
            if s.es_pad():
                s.bajo = s.alto = nota
            s.raiz = nota
            self.mostrar()
            self.tabla.item(self.tabla.selection()[0], values=self.fila(s))

    # ---------- teclado del PC ----------
    def tecla_abajo(self, e):
        k = e.keysym.lower()
        if k in self.pendientes:  # autorrepetición en Linux
            self.root.after_cancel(self.pendientes.pop(k))
        if k in TECLAS and k not in self.pulsadas:
            nota = 60 + TECLAS.index(k)
            self.pulsadas[k] = nota
            if self.aprender:
                self.aprendida(nota)
            else:
                self.motor.note_on(nota, 100)

    def tecla_arriba(self, e):
        k = e.keysym.lower()
        if k in self.pulsadas:
            self.pendientes[k] = self.root.after(30, self.soltar_tecla, k)

    def soltar_tecla(self, k):
        self.pendientes.pop(k, None)
        if k in self.pulsadas:
            self.motor.note_off(self.pulsadas.pop(k))

    def cerrar(self):
        if self.puerto:
            self.puerto.close()
        if self.motor.stream:
            self.motor.stream.close()
        self.root.destroy()


if __name__ == "__main__":
    ventana = tk.Tk()
    App(ventana)
    ventana.mainloop()
