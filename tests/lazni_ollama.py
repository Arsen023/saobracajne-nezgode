"""Lažni Ollama klijent za testove: ne treba ni Ollama ni model.

Vraća unapred zadat odgovor u delovima (kao stream=True) i merenja kao
pravi Ollama, a pamti sve pozive da test može da ih proveri.
"""

from types import SimpleNamespace


def deo(content="", thinking=None, done=False, **merenja):
    return SimpleNamespace(
        message=SimpleNamespace(content=content, thinking=thinking),
        done=done,
        done_reason=merenja.pop("done_reason", "stop" if done else None),
        load_duration=merenja.get("load_duration"),
        prompt_eval_count=merenja.get("prompt_eval_count"),
        eval_count=merenja.get("eval_count"),
        eval_duration=merenja.get("eval_duration"),
    )


class LazniOllama:
    def __init__(self, tokeni, *, razmisljanje=(), done_reason="stop", ram_gb=2.0, model="qwen3:1.7b"):
        self.tokeni = list(tokeni)
        self.razmisljanje = list(razmisljanje)
        self.done_reason = done_reason
        self.ram_gb = ram_gb
        self.model = model
        self.chat_pozivi = []
        self.generate_pozivi = []

    def chat(self, **kwargs):
        self.chat_pozivi.append(kwargs)
        delovi = [deo(thinking=t) for t in self.razmisljanje]
        delovi += [deo(content=t) for t in self.tokeni]
        delovi.append(
            deo(
                done=True,
                done_reason=self.done_reason,
                load_duration=1_500_000_000,  # 1,5 s
                prompt_eval_count=120,
                eval_count=40,
                eval_duration=2_000_000_000,  # 2 s → 20 tokena u sekundi
            )
        )
        return iter(delovi)

    def ps(self):
        modeli = []
        if self.ram_gb is not None:
            modeli.append(SimpleNamespace(model=self.model, size=self.ram_gb * 1024**3))
        return SimpleNamespace(models=modeli)

    def generate(self, **kwargs):
        self.generate_pozivi.append(kwargs)
