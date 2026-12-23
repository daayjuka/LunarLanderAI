# LunarLanderAI
## Kurulum

Proje [uv](https://docs.astral.sh/uv/) ile yönetiliyor:

```bash
uv sync
```

## Çalıştırma

```bash
uv run main.py --agent qlearning --mode train
uv run main.py --agent qlearning --mode eval --render
uv run main.py --agent dqn --mode train
uv run main.py --agent dqn --mode eval --render
```

## Deneyler ve grafikler

Her yöntem birden fazla seed ile eğitilir, en iyi model 100 bölümde (ε = 0) değerlendirilir ve sonuçlar `results/<isim>/` altına kaydedilir:

```bash
uv run experiments.py --agent random --seeds 0 1 2
uv run experiments.py --agent qlearning --seeds 0 1 2 --episodes 20000
uv run experiments.py --agent dqn --seeds 0 1 2 --episodes 1000
uv run plot.py --log-x        # plots/main/ (grafikler ve summary.md)
```

Tasarım tercihi deneyleri (ablation):

```bash
# DQN: ε azalma hızı
uv run experiments.py --agent dqn --seeds 0 1 2 --name dqn_eps0.99 --set epsilon_decay=0.99
uv run experiments.py --agent dqn --seeds 0 1 2 --name dqn_eps0.999 --set epsilon_decay=0.999
# DQN: iniş cezası (hız, eğiklik)
uv run experiments.py --agent dqn --seeds 0 1 2 --name dqn_penalty --custom-reward
# Q-learning: tablo bölme sayısı
uv run experiments.py --agent qlearning --seeds 0 1 2 --episodes 20000 --name qlearning_coarse --set "bins=(2,2,3,3,3,3)"
uv run experiments.py --agent qlearning --seeds 0 1 2 --episodes 20000 --name qlearning_fine --set "bins=(6,6,7,7,7,7)"
```

Başarısızlık analizinden çıkan iyileştirmeler:

```bash
# DQN: indikten sonra motor çalıştırma cezası
uv run experiments.py --agent dqn --seeds 0 1 2 --name dqn_ground --ground-penalty
# Q-learning: öğrenme oranının alt sınırı 0.05 yerine 0.01
uv run experiments.py --agent qlearning --seeds 0 1 2 --episodes 20000 --name qlearning_alpha0.01 --set alpha=0.01
```

Grafikler ve başarısızlık analizi (`--prefix` çıktı klasörünü belirler, `plots/<prefix>/`):

```bash
uv run analyze_failures.py --fresh --runs random qlearning qlearning_alpha0.01 dqn dqn_ground --prefix final
uv run plot.py --fresh --log-x --runs random qlearning qlearning_alpha0.01 dqn dqn_ground --prefix final
```

`--fresh`, final skorlarını eğitimde ve ayar seçiminde hiç kullanılmamış 100 yeni başlangıç durumunda (seed başına) ölçer. Ablation deneyleri `experiments.py`'nin kendi değerlendirme başlangıçlarını kullanır.

`analyze_failures.py` kayıtlı seed modellerine ihtiyaç duyar. Bunlar repoda olmadığı için önce ilgili deneyler çalıştırılmalıdır.

Video kaydı (`model/` içindeki bir modelden):

```bash
uv run main.py --agent dqn --mode train --episodes 1000 --seed 0 --checkpoints --model dqn_video.pt
uv run record_video.py --model dqn_video_early.pt --seed 1001
```




# NOTLAR

README yazarken dikkat edilmesi gerekenler:

Final skorlarını sadece plots/final/summary.md'den al. Yan deneyler farklı başlangıçlarla ölçüldüğü için aynı DQN birinde 228, diğerinde 229 görünüyor. Bunu raporda bir cümleyle açıklayın.
DQN cezasını kesin başarı gibi yazma. "Küçük ve kesin olmayan bir iyileşme" doğru ifade.
Grafikler ancak push'layınca görünür. Şu an yeni dosyaların hiçbiri GitHub'da değil.
Videoları en son ekle. github.com'da README'yi düzenlerken sürükleyip bırakman gerekiyor. Ondan sonra yerelde bir şey değiştireceksen önce pull yap.


videolar
Video	        Açıklama	                                            Ödül
early.mp4	    DQN, 100 bölüm eğitim	                                -168
middle.mp4	    DQN, 500 bölüm eğitim	                                95
final.mp4	    DQN, 1000 bölüm eğitim	                                273
failure.mp4	    Eğitilmiş DQN iniyor ama motoru kapatmıyor	            161
fixed.mp4	    Aynı başlangıç, yerde motor cezasıyla eğitilmiş DQN	    268