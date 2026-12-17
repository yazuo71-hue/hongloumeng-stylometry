# ============================================================
# Рис. 2 (слайд 6): кластеризация Ward 24 фрагментов ХЛМ
# (блоки по 5 глав, 1000 MFW, z-оценки, «манхэттенское» Delta)
# Данные: hlm_blocks_mfw_relfreq.csv — 24 строки (фрагменты),
# 1000 столбцов (относительные частоты иероглифов,
# список частот посчитан только по самому ХЛМ).
# ============================================================

d <- read.csv("hlm_blocks_mfw_relfreq.csv",
              row.names = 1, check.names = FALSE,
              fileEncoding = "UTF-8-BOM")
M <- as.matrix(d)   # 24 фрагмента x 1000 иероглифов

# --- z-оценки: z = (x - среднее) / сигма ---
mu <- colMeans(M)
sg <- apply(M, 2, sd)
sg[sg == 0] <- 1e-12
Z <- sweep(sweep(M, 2, mu, "-"), 2, sg, "/")

# --- Матрица попарных Delta ---
n <- nrow(Z)
D <- matrix(0, n, n)
for (i in 1:n) {
  D[i, ] <- rowMeans(abs(sweep(Z, 2, Z[i, ], "-")))
}

# --- Иерархическая кластеризация методом Варда ---
dimnames(D) <- list(rownames(Z), rownames(Z))
hc <- hclust(as.dist(D), method = "ward.D2")

# --- Проверка: первый разрез должен дать 16 | 8 ---
cl <- cutree(hc, 2)
cat("Фрагменты 1-16 (гл. 1-80)  в кластере:", paste(cl[1:16], collapse = " "), "\n")
cat("Фрагменты 17-24 (гл. 81-120) в кластере:", paste(cl[17:24], collapse = " "), "\n")

# --- График (горизонтальный, как на слайде 6) ---
plot(as.dendrogram(hc), horiz = TRUE,
     main = "Кластеризация Ward: 24 фрагмента ХЛМ (блоки по 5 глав)",
     xlab = "Расстояние (Ward, Burrows' Delta, 1000 MFW)")

# --- Цветной вариант (18.12.2026): fig6_ward_colored.png ---
grp <- setNames(ifelse(seq_len(n) <= 16, "#C62828", "#2E7D32"), rownames(Z))
paint <- function(node) {
  if (is.leaf(node)) {
    attr(node, "nodePar") <- c(attr(node, "nodePar"),
                               list(lab.col = grp[attr(node, "label")],
                                    lab.cex = 1.2, lab.font = 2))
  }
  node
}
den <- dendrapply(as.dendrogram(hc), paint)
par(mar = c(4, 2, 3, 9))
plot(den, horiz = TRUE,
     main = "Кластеризация Ward (ward.D2): 24 фрагмента ХЛМ",
     xlab = "Расстояние (Delta Берроуза, 1000 MFW)")
