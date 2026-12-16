# ============================================================
# Рис. 5 (слайд 5): расстояние каждой главы «Сна в красном тереме»
# до двух стилевых центров (главы 1–80 и 81–120)
# Метод: Burrows' Delta, 1000 самых частотных иероглифов (MFW),
# z-оценки, «манхэттенское» расстояние, leave-one-out.
# Данные: hlm_chapter_mfw_relfreq.csv — 120 строк (главы),
# 1000 столбцов (относительные частоты иероглифов).
# ============================================================

d <- read.csv("hlm_chapter_mfw_relfreq.csv",
              row.names = 1, check.names = FALSE,
              fileEncoding = "UTF-8-BOM")
M <- as.matrix(d)   # 120 глав x 1000 иероглифов

# --- z-оценки: z = (x - среднее) / сигма ---
mu <- colMeans(M)
sg <- apply(M, 2, sd)
sg[sg == 0] <- 1e-12
Z <- sweep(sweep(M, 2, mu, "-"), 2, sg, "/")

# --- Delta каждой главы до двух центров (leave-one-out) ---
n <- nrow(Z)
dA <- numeric(n)   # до центра глав 1-80
dB <- numeric(n)   # до центра глав 81-120
for (i in 1:n) {
  mA <- rep(TRUE, 80)
  mB <- rep(TRUE, n - 80)
  if (i <= 80) mA[i] <- FALSE else mB[i - 80] <- FALSE
  cA <- colMeans(Z[1:80, , drop = FALSE][mA, , drop = FALSE])
  cB <- colMeans(Z[81:n, , drop = FALSE][mB, , drop = FALSE])
  dA[i] <- mean(abs(Z[i, ] - cA))
  dB[i] <- mean(abs(Z[i, ] - cB))
}

# --- Проверка результата ---
okA <- sum(dA[1:80] < dB[1:80])
okB <- sum(dB[81:n] < dA[81:n])
exc <- which((dA < dB) != ((1:n) <= 80))
cat("Ближе к «своему» центру:", okA, "из 80 и", okB, "из 40\n")
cat("Исключения (главы):", exc, "\n")

# --- График ---
plot(1:n, dA, type = "l", col = "#c0392b", lwd = 1.8,
     xlab = "Глава", ylab = "Burrows' Delta",
     main = "Расстояние каждой главы до двух стилевых центров ХЛМ",
     ylim = range(c(dA, dB)))
lines(1:n, dB, col = "#e67e22", lwd = 1.8)
abline(v = 80.5, lty = 2, col = "#333333")
text(82, max(c(dA, dB)), "граница 80/81", adj = 0, cex = 0.9)
legend("topleft", bty = "n", cex = 0.9, lwd = 1.8,
       col = c("#c0392b", "#e67e22"),
       legend = c("дельта до центра глав 1-80",
                  "дельта до центра глав 81-120"))
