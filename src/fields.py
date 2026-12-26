import numpy as np

# ============== Krok 3 - Siatka pól ==============

BOARD_SIZE = 800                # bok wyprostowanej planszy (jak wzorzec)
CORNER = 0.166                  # narożnik = 16.6% boku planszy (zmierzone na wzorcu)
N_SIDE = 7                      # pól między narożnikami na jednym boku
LAST = N_SIDE + 1               # indeks ostatniej komórki w wierszu/kolumnie (8)
N_FIELDS = 4 * LAST             # 32 pola, 0 = Start (lewy górny róg wzorca)

def cell_edges(size=BOARD_SIZE):
  c = CORNER * size
  return np.concatenate(([0], np.linspace(c, size - c, LAST), [size]))

def field_cell(idx):
  side, k = divmod(idx, LAST)
  return [(0, k), (k, LAST), (LAST, LAST - k), (LAST - k, 0)][side]

CELL_TO_FIELD = {field_cell(i): i for i in range(N_FIELDS)}

def field_at(x, y, size=BOARD_SIZE):
  edges = cell_edges(size)
  col = int(np.clip(np.searchsorted(edges, x) - 1, 0, LAST))
  row = int(np.clip(np.searchsorted(edges, y) - 1, 0, LAST))
  return CELL_TO_FIELD.get((row, col))
