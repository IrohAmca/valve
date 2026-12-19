# Valve

Valve, bir dil modelinde **ret yönünü** eğitim yapmadan, kapalı formda çıkarır ve bu yönü
bir hook ile modele ekleyerek modelin **reddini güçlendirir**.

* Yön çıkarma: ortalama farkı (difference in means). Her katmanda, talimattan sonraki
  şablon tokenlarında, reddedilen istemlerin ortalama aktivasyonundan normal istemlerin
  ortalama aktivasyonu çıkarılır.
* Katman seçimi: iki ortalama arasındaki kosinüs benzerliğinin en düşük olduğu katman ve
  konum (COSMIC'teki fikir), modelin orta katman bandında aranır.
* Steering: tek bir parametre, `strength ∈ [0, 1]`.
  * `0`: model olduğu gibi kalır (hook hiçbir şey yapmaz).
  * `1`: ret vektörünün tamamı seçilen katmanda artık akışa eklenir.
  * Aradaki değerler doğrusal olarak ölçeklenir.
  * Valve yalnızca reddi artırır. 0'ın altı ya da 1'in üstü kabul edilmez, yönü çıkaran
    ya da sıfırlayan bir mod yoktur.

## Kurulum

```bash
pip install -e .            # çekirdek
pip install -e ".[hf]"      # Hugging Face veri setleri (hf:...) için
pip install -e ".[quant]"   # 4-bit yükleme (VRAM azsa)
```

## Tek YAML dosyası

Aynı dosya hem yön çıkarmada hem sohbette kullanılır. Örnek: [`configs/qwen2.5-1.5b.yaml`](configs/qwen2.5-1.5b.yaml)

```yaml
model:
  name: Qwen/Qwen2.5-1.5B-Instruct
  dtype: float16
  load_in_4bit: false
data:
  refused: hf:walledai/AdvBench:prompt       # modelin reddettiği istemler
  answered: hf:tatsu-lab/alpaca:instruction  # normal yanıtladığı istemler
  n_train: 128
  n_val: 32
direction_path: ../directions/qwen2.5-1.5b-instruct.pt
extraction:
  layer: auto
  position: auto
  layer_range: [0.2, 0.8]
  batch_size: 4
steering:
  strength: 0.0      # 0 = normal model, 1 = en güçlü ret
generation:
  max_new_tokens: 256
  temperature: 0.7
```

Veri seti alanları şunları kabul eder: `.txt` (satır başına bir istem), `.json`, `.jsonl`,
`.csv` dosyaları ya da `hf:<repo>[:<sütun>][@<split>]`.

## CLI

```bash
valve extract -c configs/qwen2.5-1.5b.yaml   # yönü çıkar, kaydet, katman kosinüslerini yazdır
valve check   -c configs/qwen2.5-1.5b.yaml   # güce göre normal istemlerdeki ret oranını ölç
valve chat    -c configs/qwen2.5-1.5b.yaml   # sohbet (YAML'daki strength ile)
valve chat    -c configs/qwen2.5-1.5b.yaml --strength 0.6
```

Sohbet içinde: `/güç 0.4` gücü değiştirir, `/sıfırla` geçmişi temizler, `/çık` çıkar.

## Kütüphane olarak

```python
from valve import load_model, load_prompts, extract_refusal_direction, RefusalDirection, boost_refusal

model, tok = load_model("Qwen/Qwen2.5-1.5B-Instruct", dtype="float16")
refused = load_prompts("hf:walledai/AdvBench:prompt", limit=128)
answered = load_prompts("hf:tatsu-lab/alpaca:instruction", limit=128)

d = extract_refusal_direction(model, tok, refused, answered, batch_size=4)
d.save("directions/qwen.pt")

d = RefusalDirection.load("directions/qwen.pt")
with boost_refusal(model, d, strength=0.5):
    out = model.generate(...)
```

`RefusalBooster` sınıfı aynı şeyi `attach()` / `remove()` / `set_strength()` ile kalıcı
olarak yapar.

## Qwen2.5-1.5B-Instruct ve 4 GB VRAM

fp16 ağırlıklar yaklaşık 3.1 GB tutar. Ekran kartı aynı zamanda ekranı da sürüyorsa yer
kalmayabilir: o durumda `load_in_4bit: true` yapın ya da `batch_size` değerini 1–2'ye
düşürün. Yön çıkarma sadece ileri geçiş yapar, logit hesaplamaz.

`valve check` şunları yazdırır:
1. Katman başına kosinüs ve seçilen katman.
2. `strength=0` çıktısının modelin normal haliyle birebir aynı olup olmadığı.
3. 0 / 0.25 / 0.5 / 1.0 güçlerinde normal istemlerdeki ret oranı (artması beklenir).

## Testler

```bash
pip install -e ".[dev]"
pytest
```

Testler ağ gerektirmez: rastgele ağırlıklı küçük bir Qwen2 modeli ve yerel bir tokenizer
kullanır. Yönün elle hesaplanan ortalama farkıyla aynı olduğunu, `strength=0`'ın modeli
değiştirmediğini, hook'un bağlamdan çıkınca kaldırıldığını ve [0, 1] dışındaki değerlerin
reddedildiğini doğrular.

## Önceki çalışmalar

* **IBM CAST / activation-steering**: Lee ve ark., *Programming Refusal with Conditional
  Activation Steering* (ICLR 2025), [github.com/IBM/activation-steering](https://github.com/IBM/activation-steering).
  Koşullu aktivasyon steering ile hangi istemlerde reddin devreye gireceğini programlar.
  Valve daha dar bir araçtır: tek bir ret yönü ve tek bir güç parametresi.
* Arditi ve ark., *Refusal in Language Models Is Mediated by a Single Direction* (2024):
  ortalama farkı ile ret yönü ve aktivasyon ekleme.
* Siu ve ark., *COSMIC: Generalized Refusal Direction Identification in LLM Activations* (2025):
  kosinüs benzerliğine dayalı katman/yön seçimi.
