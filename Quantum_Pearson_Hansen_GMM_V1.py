# Quantum_Pearson_Hansen_GMM 
# Generalized Method of Moments (GMM)



# ============================================================
# Quantum_Pearson_Hansen_GMM_V1.py
#
# Karl Pearson - Method of Moments
# Lars Peter Hansen - Generalized Method of Moments
#
# Quantum Conditional Moment Matching
# Two-Step GMM
# HAC Covariance Estimation
# Quantum Likelihood Correction
# Combinatorial Measure Preservation
# Exact Hierarchical MAP
#
# LOTO 7/39
#
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro - 16 GB RAM
#
# Lokalna kvantna simulacija.
#
# Svaki CSV se obradjuje zasebno.
# Redosled: od najstarijeg do najnovijeg kola.
#
# 
# - uklonjeno prethodno izravnavanje kardinalnosti
# - kombinatorna mera preko simetricnih polinoma
# - uslovni istorijski momenti svakog cvora
# - kvantna korekcija preko pomocnog qubita
# - dvostepeni Hansen GMM
# - provera neutralnosti stabla
# - provera normalizacije kompletne raspodele
# - egzaktni izbor dozvoljene sedmorke
#
# ============================================================


import random
import csv
import math

from pathlib import Path
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from scipy.optimize import least_squares

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.quantum_info import Operator


random.seed(39)
np.random.seed(39)


# ============================================================
# 1. KONFIGURACIJA
# ============================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_2990.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_plus_1746.csv"),
)



N = 39
K = 7

DIM = 8

MAX_RUN = 4

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

DETAILS = False

EPS = 1.0e-12
TOL = 1.0e-9

POOLING_GRID = (
    16.0,
    64.0,
    256.0,
)

HAC_GRID = (
    1,
    4,
)

COVARIANCE_SHRINKAGE = 0.10

ANGLE_LIMIT = 0.70

MAX_NFEV = 80

INITIAL_ANGLES = np.asarray(
    [
        0.10,
        0.04,
        0.08,
        0.03,
        0.09,
        0.05,
    ],
    dtype=np.float64
)


# ============================================================
# 2. STRUKTURE PODATAKA
# ============================================================

@dataclass(frozen=True)
class Parameters:

    pooling: float
    hac_lags: int


@dataclass
class Node:

    index: int
    start: int
    end: int
    middle: int
    depth: int
    left: int
    right: int

    @property
    def width(self):

        return self.end - self.start

    @property
    def left_width(self):

        return self.middle - self.start

    @property
    def right_width(self):

        return self.end - self.middle

    @property
    def leaf(self):

        return self.width == 1


@dataclass
class PreparedData:

    nodes: list
    branches: list

    odds: np.ndarray

    base: np.ndarray

    first_values: np.ndarray
    second_values: np.ndarray

    feature_amplitudes: np.ndarray

    contexts: np.ndarray

    actual_first: np.ndarray
    actual_second: np.ndarray

    instruments: np.ndarray

    depth_columns: list

    design: np.ndarray
    observed_mean: np.ndarray


@dataclass
class Model:

    prepared: PreparedData

    parameters: Parameters

    angles: np.ndarray

    first_objective: float
    second_objective: float

    converged: bool


@dataclass
class Result:

    filename: str

    validation_nll: float
    test_nll: float

    prediction: tuple

    log_probability: float

    angles: np.ndarray
    distribution: np.ndarray

    converged: bool


# ============================================================
# 3. UCITAVANJE CSV-a
# ============================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV nije pronadjen: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as handle:

        sample = handle.read(8192)

        handle.seek(0)

        try:

            dialect = csv.Sniffer().sniff(
                sample,
                delimiters=",;\t|"
            )

            reader = csv.reader(
                handle,
                dialect
            )

        except csv.Error:

            reader = csv.reader(
                handle,
                delimiter=","
            )

        for line_number, row in enumerate(
            reader,
            start=1
        ):

            if not row:
                continue

            if all(not item.strip() for item in row):
                continue

            if len(row) == 1:

                row = row[0].strip().split()

            if len(row) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"ocekivano 7 brojeva, dobijeno {len(row)}."
                )

            values = []

            try:

                for item in row:

                    value = float(item.strip())

                    if not math.isfinite(value):
                        raise ValueError

                    if not value.is_integer():
                        raise ValueError

                    values.append(int(value))

            except ValueError as exc:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravna numericka vrednost."
                ) from exc

            if len(set(values)) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "ponovljen broj."
                )

            if min(values) < 1 or max(values) > N:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "broj izvan opsega 1-39."
                )

            rows.append(sorted(values))

    if len(rows) < 100:

        raise ValueError(
            f"{path.name}: premalo istorijskih kola."
        )

    return np.asarray(
        rows,
        dtype=np.int16
    )


def encode_draws(draws):

    states = np.zeros(
        (len(draws), N),
        dtype=np.int16
    )

    states[
        np.arange(len(draws))[:, None],
        draws - 1
    ] = 1

    if not np.all(
        states.sum(axis=1) == K
    ):

        raise ArithmeticError(
            "Neispravno kodiranje kombinacija."
        )

    return states


def chronological_split(length):

    train_end = int(
        length * TRAIN_RATIO
    )

    validation_end = int(
        length *
        (TRAIN_RATIO + VALIDATION_RATIO)
    )

    if not (
        3 < train_end
        < validation_end
        < length
    ):

        raise ValueError(
            "Neispravna hronoloska podela."
        )

    return train_end, validation_end


# ============================================================
# 4. HIJERARHIJSKO STABLO
#
# Stablo predstavlja faktorizaciju raspodele.
# Sam polozaj broja u stablu ne sme mu dati prednost.
# ============================================================

def build_tree(width):

    nodes = []

    def create(start, end, depth):

        index = len(nodes)

        node = Node(
            index=index,
            start=start,
            end=end,
            middle=(start + end) // 2,
            depth=depth,
            left=-1,
            right=-1
        )

        nodes.append(node)

        if end - start > 1:

            node.left = create(
                start,
                node.middle,
                depth + 1
            )

            node.right = create(
                node.middle,
                end,
                depth + 1
            )

        return index

    create(0, width, 0)

    return nodes


def internal_nodes(nodes):

    return [
        node
        for node in nodes
        if not node.leaf
    ]


def feasible_counts(node, count):

    lower = max(
        0,
        count - node.right_width
    )

    upper = min(
        count,
        node.left_width
    )

    return lower, upper


def node_counts(states, nodes):

    prefix = np.zeros(
        (
            len(states),
            states.shape[1] + 1
        ),
        dtype=np.int16
    )

    prefix[:, 1:] = np.cumsum(
        states,
        axis=1,
        dtype=np.int16
    )

    counts = np.empty(
        (
            len(states),
            len(nodes)
        ),
        dtype=np.int16
    )

    for node in nodes:

        counts[:, node.index] = (
            prefix[:, node.end]
            -
            prefix[:, node.start]
        )

    return counts


# ============================================================
# 5. EMPIRIJSKA OSNOVNA MERA
#
# Osnovni parametri se procenjuju iz istorije treninga.
#
# Koriste se svi poznati naslednici istorijskih prelaza.
#
# Osnovna mera je samo pocetna tacka modela.
# Konacnu raspodelu menjaju nauceni momenti i Qiskit.
# ============================================================

def learn_empirical_odds(history):

    following = history[1:].astype(
        np.float64
    )

    probabilities = following.mean(
        axis=0
    )

    probabilities = np.clip(
        probabilities,
        EPS,
        1.0 - EPS
    )

    odds = (
        probabilities
        /
        (1.0 - probabilities)
    )

    if not np.all(np.isfinite(odds)):

        raise ArithmeticError(
            "Neispravna osnovna mera."
        )

    if np.any(odds <= 0.0):

        raise ArithmeticError(
            "Nepozitivna osnovna mera."
        )

    return odds


# ============================================================
# 6. ELEMENTARNI SIMETRICNI POLINOMI
#
# E_v(k) = suma proizvoda empirijskih odnosa
#          za sve k-podskupove cvora v.
#
# Za list:
#
# E_v(0) = 1
# E_v(1) = odds_j
#
# Za unutrasnji cvor:
#
# E_v(k) = suma_a E_left(a) E_right(k-a)
#
# Ovo uklanja strukturni problem. 
# ============================================================

def subtree_polynomials(
    nodes,
    odds
):

    polynomials = np.zeros(
        (
            len(nodes),
            DIM
        ),
        dtype=np.float64
    )

    for node in reversed(nodes):

        if node.leaf:

            polynomials[
                node.index,
                0
            ] = 1.0

            polynomials[
                node.index,
                1
            ] = odds[node.start]

            continue

        left = polynomials[node.left]
        right = polynomials[node.right]

        convolution = np.convolve(
            left,
            right
        )

        polynomials[node.index] = (
            convolution[:DIM]
        )

    if not np.all(
        np.isfinite(polynomials)
    ):

        raise ArithmeticError(
            "Neispravni simetricni polinomi."
        )

    return polynomials


# ============================================================
# 7. KOMBINATORNO ISPRAVNA POCETNA RASPODELA
#
# P_v(a | k) =
#
# E_left(a) E_right(k-a) / E_v(k)
#
# Proizvod svih lokalnih raspodela za kombinaciju S:
#
# P_base(S) = proizvod_j odds_j / E_root(7)
#
# Rezultat je nezavisan od nacina podele stabla.
# ============================================================

def combinatorial_base(
    nodes,
    odds
):

    branches = internal_nodes(
        nodes
    )

    polynomials = subtree_polynomials(
        nodes,
        odds
    )

    base = np.zeros(
        (
            len(branches),
            DIM,
            DIM
        ),
        dtype=np.float64
    )

    for position, node in enumerate(branches):

        for count in range(
            min(K, node.width) + 1
        ):

            lower, upper = feasible_counts(
                node,
                count
            )

            denominator = float(
                polynomials[
                    node.index,
                    count
                ]
            )

            if denominator <= 0.0:

                raise ArithmeticError(
                    "Nulta kombinatorna particiona funkcija."
                )

            for left_count in range(
                lower,
                upper + 1
            ):

                right_count = (
                    count - left_count
                )

                numerator = (
                    polynomials[
                        node.left,
                        left_count
                    ]
                    *
                    polynomials[
                        node.right,
                        right_count
                    ]
                )

                base[
                    position,
                    count,
                    left_count
                ] = (
                    numerator / denominator
                )

            mass = float(
                base[
                    position,
                    count
                ].sum()
            )

            if not math.isclose(
                mass,
                1.0,
                abs_tol=TOL,
                rel_tol=0.0
            ):

                raise ArithmeticError(
                    "Osnovna lokalna raspodela nije normalizovana."
                )

    return base


# ============================================================
# 8. ISTORIJSKI INSTRUMENTI
#
# z = -1, 0, +1
#
# Relativna gustina prethodnog kola u dve grane.
#
# Koristi se iskljucivo prethodno poznato kolo.
# ============================================================

def temporal_instruments(
    previous_counts,
    branches
):

    instruments = np.zeros(
        (
            len(previous_counts),
            len(branches)
        ),
        dtype=np.int8
    )

    for position, node in enumerate(branches):

        left = previous_counts[
            :,
            node.left
        ].astype(np.int32)

        right = previous_counts[
            :,
            node.right
        ].astype(np.int32)

        difference = (
            left * node.right_width
            -
            right * node.left_width
        )

        instruments[:, position] = (
            np.sign(difference).astype(
                np.int8
            )
        )

    return instruments


# ============================================================
# 9. PEARSONOVI CENTRIRANI MOMENTI
#
# x = standardizovano odstupanje lokalne kardinalnosti
#     od kombinatorne osnovne mere.
#
# m1 = x
#
# m2 = x^2 - E_base(x^2)
#
# Oba momenta imaju ocekivanje nula pod osnovnom merom.
#
# Standardizacija ne namece normalnu raspodelu.
# ============================================================

def centered_moment_values(base):

    values = np.arange(
        DIM,
        dtype=np.float64
    )

    mean = np.sum(
        base * values[None, None, :],
        axis=2,
        keepdims=True
    )

    centered = (
        values[None, None, :]
        -
        mean
    )

    variance = np.sum(
        base * centered ** 2,
        axis=2,
        keepdims=True
    )

    first = centered / np.sqrt(
        variance + 0.25
    )

    first = np.where(
        base > 0.0,
        first,
        0.0
    )

    second = first ** 2

    second_mean = np.sum(
        base * second,
        axis=2,
        keepdims=True
    )

    second = np.where(
        base > 0.0,
        second - second_mean,
        0.0
    )

    if not np.allclose(
        np.sum(
            base * first,
            axis=2
        ),
        0.0,
        atol=TOL,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Prvi moment nije centriran."
        )

    if not np.allclose(
        np.sum(
            base * second,
            axis=2
        ),
        0.0,
        atol=TOL,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Drugi moment nije centriran."
        )

    return first, second


# ============================================================
# 10. UCENJE LOKALNIH USLOVNIH MOMENATA
#
# Za svaki cvor, kardinalnost i istorijski instrument:
#
# delta_1 = suma x / (n + pooling)
#
# delta_2 = suma m2 / (n + pooling)
#
# Retki konteksti imaju slabiji uticaj.
#
# Nevidjeni konteksti zadrzavaju osnovnu
# kombinatornu raspodelu.
# ============================================================

def empirical_moment_features(
    contexts,
    first_actual,
    second_actual,
    first_values,
    second_values,
    pooling
):

    branch_count = first_values.shape[0]

    context_count = (
        branch_count * DIM * 3
    )

    flat_contexts = contexts.ravel()

    exposure = np.bincount(
        flat_contexts,
        minlength=context_count
    ).astype(np.float64)

    first_sum = np.bincount(
        flat_contexts,
        weights=first_actual.ravel(),
        minlength=context_count
    )

    second_sum = np.bincount(
        flat_contexts,
        weights=second_actual.ravel(),
        minlength=context_count
    )

    delta_first = (
        first_sum
        /
        (exposure + pooling)
    ).reshape(
        branch_count,
        DIM,
        3
    )

    delta_second = (
        second_sum
        /
        (exposure + pooling)
    ).reshape(
        branch_count,
        DIM,
        3
    )

    first_feature = np.tanh(
        delta_first[:, :, :, None]
        *
        first_values[:, :, None, :]
    )

    second_feature = np.tanh(
        delta_second[:, :, :, None]
        *
        second_values[:, :, None, :]
    )

    return first_feature, second_feature


# ============================================================
# 11. KODIRANJE MOMENATA U KVANTNE AMPLITUDE
#
# Dva qubita nose informacije o momentima.
#
# P(q0=1) = (1 + feature_1) / 2
# P(q1=1) = (1 + feature_2) / 2
#
# Treci qubit predstavlja pomocni qubit prihvatanja.
#
# Raspodela kardinalnosti ostaje dodatni registar
# pri direktnoj NEXT simulaciji.
# ============================================================

def encode_feature_amplitudes(
    first_feature,
    second_feature
):

    p = np.clip(
        0.5 * (1.0 + first_feature),
        0.0,
        1.0
    )

    q = np.clip(
        0.5 * (1.0 + second_feature),
        0.0,
        1.0
    )

    amplitudes = np.stack(
        (
            np.sqrt((1.0 - p) * (1.0 - q)),
            np.sqrt(p * (1.0 - q)),
            np.sqrt((1.0 - p) * q),
            np.sqrt(p * q),
        ),
        axis=-1
    )

    norms = np.sum(
        amplitudes ** 2,
        axis=-1
    )

    if not np.allclose(
        norms,
        1.0,
        atol=TOL,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Amplitude karakteristika nisu normalizovane."
        )

    return amplitudes


# ============================================================
# 12. PARAMETRIZOVANO QISKIT KOLO V2
#
# q0 = prvi moment
# q1 = drugi moment
# q2 = pomocni qubit
#
# Za svaki istorijski instrument postoje dva
# zasebna naucena ugla.
#
# Kontrolisane rotacije menjaju verovatnocu
# prihvatanja svake moguce kardinalnosti.
#
# Pri nultim uglovima pomocni qubit ima
# verovatnocu 1/2 za sve kardinalnosti.
#
# Posle normalizacije osnovna mera ostaje nepromenjena.
# ============================================================

def build_quantum_circuit(
    angles,
    context
):

    if context not in (0, 1, 2):

        raise ValueError(
            "Neispravan kvantni kontekst."
        )

    alpha = float(
        angles[2 * context]
    )

    beta = float(
        angles[2 * context + 1]
    )

    circuit = QuantumCircuit(3)

    circuit.ry(
        math.pi / 2.0 - alpha - beta,
        2
    )

    circuit.cry(
        2.0 * alpha,
        0,
        2
    )

    circuit.cry(
        2.0 * beta,
        1,
        2
    )

    return circuit


# ============================================================
# 13. QISKIT KVANTNA KOREKCIJA
#
# Za svaki lokalni kontekst Qiskit izracunava
# operator parametrizovanog kola.
#
# P_out(a) je proporcionalno:
#
# P_base(a) * P(ancilla=1 | a)
#
# Nedozvoljene kardinalnosti imaju nultu masu.
#
# Nema nekontrolisanog preliva amplituda
# iz cestih u retke kardinalnosti.
# ============================================================

def quantum_distributions(
    prepared,
    angles
):

    base = prepared.base

    features = prepared.feature_amplitudes

    branch_count = len(
        prepared.branches
    )

    result = np.zeros(
        (
            branch_count,
            DIM,
            3,
            DIM
        ),
        dtype=np.float64
    )

    for context in range(3):

        circuit = build_quantum_circuit(
            angles,
            context
        )

        matrix = np.asarray(
            Operator(circuit).data,
            dtype=np.complex128
        )

        # Ulazni pomocni qubit je |0>.
        # Izlazni pomocni qubit mora biti |1>.

        accepted_operator = matrix[
            4:8,
            0:4
        ]

        initial = features[
            :,
            :,
            context,
            :,
            :
        ]

        accepted = np.einsum(
            "ij,bkaj->bkai",
            accepted_operator,
            initial,
            optimize=False
        )

        likelihood = np.sum(
            np.abs(accepted) ** 2,
            axis=-1
        )

        unnormalized = (
            base * likelihood
        )

        mass = unnormalized.sum(
            axis=2,
            keepdims=True
        )

        active = (
            base.sum(axis=2) > 0.0
        )

        if np.any(
            mass[..., 0][active] <= EPS
        ):

            raise ArithmeticError(
                "Nulta kvantna normalizacija."
            )

        result[
            :,
            :,
            context,
            :
        ] = np.divide(
            unnormalized,
            mass,
            out=np.zeros_like(
                unnormalized
            ),
            where=mass > 0.0
        )

    if not np.all(np.isfinite(result)):

        raise ArithmeticError(
            "Neispravna kvantna raspodela."
        )

    if np.any(result < 0.0):

        raise ArithmeticError(
            "Negativna kvantna verovatnoca."
        )

    return result


# ============================================================
# 14. DIREKTNA NEXT QISKIT SIMULACIJA
#
# Ukupno sest qubita:
#
# q0, q1 = momenti
# q2     = pomocni qubit
# q3-q5  = kardinalnost 0-7
#
# Pocetne amplitude kardinalnosti:
#
# sqrt(P_base(a))
#
# Qiskit spregne pomocni qubit sa informacijama
# o istorijskim momentima i kardinalnosti.
#
# Postselekcija pomocnog qubita daje zavrsnu
# uslovnu raspodelu konkretnog cvora.
# ============================================================

def direct_quantum_next(
    model,
    instruments
):

    prepared = model.prepared

    base = prepared.base

    features = prepared.feature_amplitudes

    distribution = np.zeros_like(
        base
    )

    circuits = [
        build_quantum_circuit(
            model.angles,
            context
        )
        for context in range(3)
    ]

    for position, node in enumerate(
        prepared.branches
    ):

        context = int(
            instruments[position] + 1
        )

        for count in range(
            min(K, node.width) + 1
        ):

            initial = np.zeros(
                (DIM, 8),
                dtype=np.complex128
            )

            initial[:, :4] = (
                np.sqrt(
                    base[
                        position,
                        count
                    ]
                )[:, None]
                *
                features[
                    position,
                    count,
                    context,
                    :,
                    :
                ]
            )

            norm = float(
                np.linalg.norm(
                    initial.ravel()
                )
            )

            if not math.isclose(
                norm,
                1.0,
                abs_tol=TOL,
                rel_tol=0.0
            ):

                raise ArithmeticError(
                    "Pocetno NEXT stanje nije normalizovano."
                )

            state = Statevector(
                initial.ravel()
            )

            evolved = state.evolve(
                circuits[context],
                qargs=[0, 1, 2]
            )

            amplitudes = np.asarray(
                evolved.data
            ).reshape(
                DIM,
                8
            )

            accepted = amplitudes[
                :,
                4:8
            ]

            probabilities = np.sum(
                np.abs(accepted) ** 2,
                axis=1
            )

            total = float(
                probabilities.sum()
            )

            if total <= EPS:

                raise ArithmeticError(
                    "Neuspesna NEXT postselekcija."
                )

            distribution[
                position,
                count
            ] = (
                probabilities / total
            )

    # Poredjenje sa vektorizovanim Qiskit operatorima.

    vectorized = quantum_distributions(
        prepared,
        model.angles
    )

    selected = vectorized[
        np.arange(len(prepared.branches)),
        :,
        instruments.astype(np.int64) + 1,
        :
    ]

    if not np.allclose(
        distribution,
        selected,
        atol=TOL,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Direktna i vektorizovana Quantum raspodela se razlikuju."
        )

    return distribution


# ============================================================
# 15. PRIPREMA PEARSON-HANSEN MOMENATA
# ============================================================

def prepare_training_data(
    history,
    pooling
):

    nodes = build_tree(
        history.shape[1]
    )

    branches = internal_nodes(
        nodes
    )

    counts = node_counts(
        history,
        nodes
    )

    previous = counts[:-1]
    following = counts[1:]

    sample_count = len(previous)

    branch_count = len(branches)

    odds = learn_empirical_odds(
        history
    )

    base = combinatorial_base(
        nodes,
        odds
    )

    first_values, second_values = (
        centered_moment_values(
            base
        )
    )

    instruments = temporal_instruments(
        previous,
        branches
    ).astype(np.int64)

    parent_indices = np.asarray(
        [
            node.index
            for node in branches
        ],
        dtype=np.int64
    )

    left_indices = np.asarray(
        [
            node.left
            for node in branches
        ],
        dtype=np.int64
    )

    total = following[
        :,
        parent_indices
    ].astype(np.int64)

    left = following[
        :,
        left_indices
    ].astype(np.int64)

    positions = np.arange(
        branch_count,
        dtype=np.int64
    )

    actual_first = first_values[
        positions[None, :],
        total,
        left
    ]

    actual_second = second_values[
        positions[None, :],
        total,
        left
    ]

    contexts = (
        (
            positions[None, :] * DIM
            +
            total
        )
        *
        3
        +
        instruments
        +
        1
    )

    first_feature, second_feature = (
        empirical_moment_features(
            contexts,
            actual_first,
            actual_second,
            first_values,
            second_values,
            pooling
        )
    )

    feature_amplitudes = (
        encode_feature_amplitudes(
            first_feature,
            second_feature
        )
    )

    depths = np.asarray(
        [
            node.depth
            for node in branches
        ],
        dtype=np.int64
    )

    depth_count = int(
        depths.max() + 1
    )

    depth_columns = [
        np.flatnonzero(
            depths == depth
        )
        for depth in range(depth_count)
    ]

    context_count = (
        branch_count * DIM * 3
    )

    design = np.zeros(
        (
            depth_count,
            3,
            context_count
        ),
        dtype=np.float64
    )

    observed_mean = np.zeros(
        (
            depth_count,
            6
        ),
        dtype=np.float64
    )

    # Momentni uslovi se odvojeno racunaju
    # za svaki istorijski instrument.

    for depth, columns in enumerate(
        depth_columns
    ):

        if len(columns) == 0:
            continue

        scale = float(
            sample_count * len(columns)
        )

        ids = contexts[
            :,
            columns
        ].ravel()

        z = instruments[
            :,
            columns
        ].ravel()

        first = actual_first[
            :,
            columns
        ].ravel()

        second = actual_second[
            :,
            columns
        ].ravel()

        for context in range(3):

            mask = (
                z == context - 1
            )

            design[
                depth,
                context
            ] = np.bincount(
                ids[mask],
                minlength=context_count
            ) / scale

            observed_mean[
                depth,
                2 * context
            ] = (
                first[mask].sum()
                /
                scale
            )

            observed_mean[
                depth,
                2 * context + 1
            ] = (
                second[mask].sum()
                /
                scale
            )

    return PreparedData(
        nodes=nodes,
        branches=branches,
        odds=odds,
        base=base,
        first_values=first_values,
        second_values=second_values,
        feature_amplitudes=feature_amplitudes,
        contexts=contexts,
        actual_first=actual_first,
        actual_second=actual_second,
        instruments=instruments,
        depth_columns=depth_columns,
        design=design,
        observed_mean=observed_mean
    )


# ============================================================
# 16. TEORIJSKI KVANTNI MOMENTI
# ============================================================

def quantum_moments(
    probabilities,
    prepared
):

    first = np.einsum(
        "bkza,bka->bkz",
        probabilities,
        prepared.first_values,
        optimize=False
    )

    second = np.einsum(
        "bkza,bka->bkz",
        probabilities,
        prepared.second_values,
        optimize=False
    )

    return first.ravel(), second.ravel()


def mean_residual(
    probabilities,
    prepared
):

    first, second = quantum_moments(
        probabilities,
        prepared
    )

    predicted = np.zeros_like(
        prepared.observed_mean
    )

    predicted[:, 0::2] = np.einsum(
        "dzc,c->dz",
        prepared.design,
        first,
        optimize=False
    )

    predicted[:, 1::2] = np.einsum(
        "dzc,c->dz",
        prepared.design,
        second,
        optimize=False
    )

    return (
        prepared.observed_mean
        -
        predicted
    ).ravel()


# ============================================================
# 17. POJEDINACNI MOMENTNI REZIDUALI
# ============================================================

def historical_residuals(
    probabilities,
    prepared
):

    first, second = quantum_moments(
        probabilities,
        prepared
    )

    first_error = (
        prepared.actual_first
        -
        first[prepared.contexts]
    )

    second_error = (
        prepared.actual_second
        -
        second[prepared.contexts]
    )

    sample_count = len(first_error)

    depth_count = len(
        prepared.depth_columns
    )

    residuals = np.zeros(
        (
            sample_count,
            depth_count,
            6
        ),
        dtype=np.float64
    )

    for depth, columns in enumerate(
        prepared.depth_columns
    ):

        if len(columns) == 0:
            continue

        z = prepared.instruments[
            :,
            columns
        ]

        first_local = first_error[
            :,
            columns
        ]

        second_local = second_error[
            :,
            columns
        ]

        for context in range(3):

            mask = (
                z == context - 1
            )

            residuals[
                :,
                depth,
                2 * context
            ] = (
                first_local * mask
            ).mean(axis=1)

            residuals[
                :,
                depth,
                2 * context + 1
            ] = (
                second_local * mask
            ).mean(axis=1)

    return residuals.reshape(
        sample_count,
        -1
    )


# ============================================================
# 18. HAC KOVARIJANSA
#
# Newey-West sa Bartlettovim jezgrom.
# ============================================================

def hac_covariance(
    residuals,
    lags
):

    sample_count = len(residuals)

    centered = (
        residuals
        -
        residuals.mean(
            axis=0,
            keepdims=True
        )
    )

    covariance = (
        centered.T @ centered
    ) / sample_count

    effective = min(
        lags,
        sample_count - 1
    )

    for lag in range(
        1,
        effective + 1
    ):

        kernel = (
            1.0
            -
            lag / (effective + 1.0)
        )

        gamma = (
            centered[lag:].T
            @
            centered[:-lag]
        ) / sample_count

        covariance += (
            kernel
            *
            (gamma + gamma.T)
        )

    covariance = 0.5 * (
        covariance + covariance.T
    )

    diagonal = np.maximum(
        np.diag(covariance),
        0.0
    )

    covariance = (
        (1.0 - COVARIANCE_SHRINKAGE)
        *
        covariance
        +
        COVARIANCE_SHRINKAGE
        *
        np.diag(diagonal)
    )

    if not np.all(np.isfinite(covariance)):

        raise ArithmeticError(
            "Neispravna HAC kovarijansa."
        )

    return covariance


def covariance_whitener(covariance):

    eigenvalues, eigenvectors = (
        np.linalg.eigh(
            covariance
        )
    )

    maximum = float(
        eigenvalues.max()
    )

    if maximum <= EPS:

        return np.eye(
            len(covariance),
            dtype=np.float64
        )

    threshold = max(
        EPS,
        maximum * 1.0e-8
    )

    active = eigenvalues > threshold

    transform = (
        eigenvectors[:, active].T
        /
        np.sqrt(
            eigenvalues[active, None]
        )
    )

    return transform


# ============================================================
# 19. DVOSTEPENI HANSEN GMM
#
# Prvi korak koristi neposredne momentne uslove.
#
# Drugi korak koristi kovarijansu njihovih reziduala.
#
# Svaka evaluacija koristi parametrizovano
# Qiskit kvantno kolo.
# ============================================================

def fit_prepared_model(
    prepared,
    parameters
):

    def stage_one(angles):

        probabilities = quantum_distributions(
            prepared,
            angles
        )

        return mean_residual(
            probabilities,
            prepared
        )

    first = least_squares(
        stage_one,
        INITIAL_ANGLES.copy(),
        method="trf",
        bounds=(
            -ANGLE_LIMIT,
            ANGLE_LIMIT
        ),
        max_nfev=MAX_NFEV,
        ftol=1.0e-10,
        xtol=1.0e-10,
        gtol=1.0e-10
    )

    if not np.all(np.isfinite(first.x)):

        raise ArithmeticError(
            "Neispravan prvi GMM korak."
        )

    probabilities = quantum_distributions(
        prepared,
        first.x
    )

    residuals = historical_residuals(
        probabilities,
        prepared
    )

    direct = residuals.mean(
        axis=0
    )

    compressed = mean_residual(
        probabilities,
        prepared
    )

    if not np.allclose(
        direct,
        compressed,
        atol=TOL,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Direktni i kompresovani momenti se razlikuju."
        )

    covariance = hac_covariance(
        residuals,
        parameters.hac_lags
    )

    transform = covariance_whitener(
        covariance
    )

    def stage_two(angles):

        probabilities = quantum_distributions(
            prepared,
            angles
        )

        residual = mean_residual(
            probabilities,
            prepared
        )

        return transform @ residual

    second = least_squares(
        stage_two,
        first.x.copy(),
        method="trf",
        bounds=(
            -ANGLE_LIMIT,
            ANGLE_LIMIT
        ),
        max_nfev=MAX_NFEV,
        ftol=1.0e-10,
        xtol=1.0e-10,
        gtol=1.0e-10
    )

    if not np.all(np.isfinite(second.x)):

        raise ArithmeticError(
            "Neispravan drugi GMM korak."
        )

    return Model(
        prepared=prepared,
        parameters=parameters,
        angles=second.x.copy(),
        first_objective=float(
            first.fun @ first.fun
        ),
        second_objective=float(
            second.fun @ second.fun
        ),
        converged=bool(
            first.success and second.success
        )
    )


def fit_model(
    history,
    parameters
):

    prepared = prepare_training_data(
        history,
        parameters.pooling
    )

    return fit_prepared_model(
        prepared,
        parameters
    )


# ============================================================
# 20. HRONOLOSKO OCENJIVANJE
# ============================================================

def interval_nll(
    model,
    states,
    start,
    end
):

    if not 1 <= start < end <= len(states):

        raise ValueError(
            "Neispravan interval ocenjivanja."
        )

    prepared = model.prepared

    probabilities = quantum_distributions(
        prepared,
        model.angles
    )

    counts = node_counts(
        states[start - 1:end],
        prepared.nodes
    )

    instruments = temporal_instruments(
        counts[:-1],
        prepared.branches
    ).astype(np.int64)

    actual = counts[1:]

    log_probability = np.zeros(
        len(actual),
        dtype=np.float64
    )

    for position, node in enumerate(
        prepared.branches
    ):

        total = actual[
            :,
            node.index
        ].astype(np.int64)

        left = actual[
            :,
            node.left
        ].astype(np.int64)

        context = (
            instruments[:, position]
            +
            1
        )

        selected = probabilities[
            position,
            total,
            context,
            left
        ]

        if np.any(selected <= 0.0):

            return math.inf

        log_probability += np.log(
            selected
        )

    if not np.all(np.isfinite(log_probability)):

        raise ArithmeticError(
            "Neispravna log-verovatnoca."
        )

    if np.any(log_probability > TOL):

        raise ArithmeticError(
            "Verovatnoca prelazi 1."
        )

    return float(
        -log_probability.mean()
    )


# ============================================================
# 21. VALIDACIJA PARAMETARA
# ============================================================

def select_parameters(
    states,
    train_end,
    validation_end
):

    history = states[:train_end]

    best_loss = math.inf
    best_parameters = None
    best_convergence = False

    for pooling in POOLING_GRID:

        prepared = prepare_training_data(
            history,
            pooling
        )

        for hac_lags in HAC_GRID:

            parameters = Parameters(
                pooling=float(pooling),
                hac_lags=int(hac_lags)
            )

            model = fit_prepared_model(
                prepared,
                parameters
            )

            loss = interval_nll(
                model,
                states,
                train_end,
                validation_end
            )

            if DETAILS:

                print(
                    f"Pooling {pooling:.1f} | "
                    f"HAC {hac_lags} | "
                    f"NLL {loss:.8f}"
                )

            if loss < best_loss:

                best_loss = loss

                best_parameters = parameters

                best_convergence = (
                    model.converged
                )

    if best_parameters is None:

        raise ArithmeticError(
            "Validacija nije pronasla parametre."
        )

    return (
        best_parameters,
        best_loss,
        best_convergence
    )


# ============================================================
# 22. NEZAVISNI TEST
# ============================================================

def evaluate_test(
    states,
    validation_end,
    parameters
):

    model = fit_model(
        states[:validation_end],
        parameters
    )

    loss = interval_nll(
        model,
        states,
        validation_end,
        len(states)
    )

    return loss, model.converged


# ============================================================
# 23. PROVERA NORMALIZACIJE STABLA
# ============================================================

def verify_tree_normalization(
    nodes,
    distribution,
    selected=K
):

    branches = internal_nodes(
        nodes
    )

    positions = {
        node.index: index
        for index, node in enumerate(
            branches
        )
    }

    partitions = {}

    for node in reversed(nodes):

        values = np.zeros(
            selected + 1,
            dtype=np.float64
        )

        if node.leaf:

            values[0] = 1.0

            if selected >= 1:
                values[1] = 1.0

            partitions[node.index] = values

            continue

        position = positions[
            node.index
        ]

        for count in range(
            min(selected, node.width) + 1
        ):

            lower, upper = feasible_counts(
                node,
                count
            )

            total = 0.0

            for left in range(
                lower,
                upper + 1
            ):

                right = count - left

                total += (
                    distribution[
                        position,
                        count,
                        left
                    ]
                    *
                    partitions[node.left][left]
                    *
                    partitions[node.right][right]
                )

            values[count] = total

            if not math.isclose(
                total,
                1.0,
                abs_tol=TOL,
                rel_tol=0.0
            ):

                raise ArithmeticError(
                    "Podstablo nije normalizovano."
                )

        partitions[node.index] = values

    if not math.isclose(
        float(partitions[0][selected]),
        1.0,
        abs_tol=TOL,
        rel_tol=0.0
    ):

        raise ArithmeticError(
            "Kompletna raspodela nije normalizovana."
        )


# ============================================================
# 24. EGZAKTNI HIJERARHIJSKI MAP
#
# Stanje:
#
# k = kardinalnost
# p = pocetni uzastopni niz
# s = zavrsni uzastopni niz
#
# Pri spajanju:
#
# suffix_left + prefix_right <= MAX_RUN
#
# Ogranicenje je deo prostora pretrage.
# ============================================================

def exact_tree_map(
    nodes,
    distribution,
    selected=K,
    max_run=MAX_RUN
):

    branches = internal_nodes(
        nodes
    )

    lookup = {
        node.index: position
        for position, node in enumerate(
            branches
        )
    }

    tables = {}

    for node in reversed(nodes):

        if node.leaf:

            table = {
                (0, 0, 0): (
                    0.0,
                    0
                )
            }

            if selected >= 1 and max_run >= 1:

                table[(1, 1, 1)] = (
                    0.0,
                    1 << node.start
                )

            tables[node.index] = table

            continue

        left_table = tables.pop(
            node.left
        )

        right_table = tables.pop(
            node.right
        )

        position = lookup[
            node.index
        ]

        current = {}

        for left_key, left_value in (
            left_table.items()
        ):

            left_count, left_prefix, left_suffix = (
                left_key
            )

            left_score, left_mask = (
                left_value
            )

            for right_key, right_value in (
                right_table.items()
            ):

                (
                    right_count,
                    right_prefix,
                    right_suffix
                ) = right_key

                right_score, right_mask = (
                    right_value
                )

                count = (
                    left_count + right_count
                )

                if count > selected:
                    continue

                if (
                    left_suffix + right_prefix
                    >
                    max_run
                ):
                    continue

                probability = float(
                    distribution[
                        position,
                        count,
                        left_count
                    ]
                )

                if probability <= 0.0:
                    continue

                if left_count == node.left_width:

                    prefix = (
                        node.left_width
                        +
                        right_prefix
                    )

                else:

                    prefix = left_prefix

                if right_count == node.right_width:

                    suffix = (
                        node.right_width
                        +
                        left_suffix
                    )

                else:

                    suffix = right_suffix

                score = (
                    left_score
                    +
                    right_score
                    +
                    math.log(probability)
                )

                mask = (
                    left_mask | right_mask
                )

                key = (
                    count,
                    prefix,
                    suffix
                )

                old = current.get(key)

                if (
                    old is None
                    or score > old[0]
                    or (
                        score == old[0]
                        and mask < old[1]
                    )
                ):

                    current[key] = (
                        score,
                        mask
                    )

        if not current:

            raise ArithmeticError(
                "Prazno MAP podstablo."
            )

        tables[node.index] = current

    candidates = [
        value
        for key, value in tables[0].items()
        if key[0] == selected
    ]

    if not candidates:

        raise ArithmeticError(
            "Nema dozvoljene kombinacije."
        )

    score, mask = max(
        candidates,
        key=lambda item: (
            item[0],
            -item[1]
        )
    )

    if mask.bit_count() != selected:

        raise ArithmeticError(
            "Neispravna MAP kardinalnost."
        )

    return mask, score


# ============================================================
# 25. REKONSTRUKCIJA VEROVATNOCE
# ============================================================

def mask_to_numbers(mask):

    numbers = []

    while mask:

        lowest = mask & -mask

        numbers.append(
            lowest.bit_length()
        )

        mask ^= lowest

    return tuple(numbers)


def longest_run(numbers):

    numbers = tuple(
        sorted(int(value) for value in numbers)
    )

    if not numbers:
        return 0

    current = 1
    longest = 1

    for first, second in zip(
        numbers,
        numbers[1:]
    ):

        if second == first + 1:

            current += 1

        else:

            current = 1

        longest = max(
            longest,
            current
        )

    return longest


def validate_prediction(numbers):

    if len(numbers) != K:

        raise ArithmeticError(
            "NEXT nema sedam brojeva."
        )

    if len(set(numbers)) != K:

        raise ArithmeticError(
            "NEXT ima duplikate."
        )

    if min(numbers) < 1 or max(numbers) > N:

        raise ArithmeticError(
            "NEXT je izvan opsega 1-39."
        )

    if longest_run(numbers) > MAX_RUN:

        raise ArithmeticError(
            "NEXT ima vise od cetiri uzastopna broja."
        )


def reconstruction_score(
    nodes,
    distribution,
    mask
):

    score = 0.0

    for position, node in enumerate(
        internal_nodes(nodes)
    ):

        parent_mask = (
            ((1 << node.width) - 1)
            <<
            node.start
        )

        left_mask = (
            ((1 << node.left_width) - 1)
            <<
            node.start
        )

        total = (
            mask & parent_mask
        ).bit_count()

        left = (
            mask & left_mask
        ).bit_count()

        probability = float(
            distribution[
                position,
                total,
                left
            ]
        )

        if probability <= 0.0:
            return -math.inf

        score += math.log(
            probability
        )

    return score


# ============================================================
# 26. NOVA PROVERA NEUTRALNOSTI STABLA
#
# Deterministicki kontrolni primer sa jednakim
# ulaznim odnosima.
#
# Jednaki odnosi se koriste samo za internu proveru.
# Ne koriste se kao pretpostavka stvarnog modela.
#
# Sve sedmorke moraju imati jednaku osnovnu masu
# nezavisno od polozaja brojeva u stablu.
#
# Posebno se proverava problematicna kombinacija V1.
# ============================================================

def verify_tree_neutrality():

    nodes = build_tree(
        N
    )

    odds = np.ones(
        N,
        dtype=np.float64
    )

    base = combinatorial_base(
        nodes,
        odds
    )

    expected = (
        -math.log(
            math.comb(N, K)
        )
    )

    test_combinations = (
        (1, 2, 3, 4, 6, 7, 8),
        (1, 7, 13, 19, 25, 31, 39),
        (3, 9, 15, 21, 27, 33, 38),
        (10, 11, 12, 13, 14, 15, 16),
        (32, 33, 34, 35, 37, 38, 39),
        (2, 8, 14, 20, 26, 32, 37),
    )

    for numbers in test_combinations:

        mask = sum(
            1 << (number - 1)
            for number in numbers
        )

        calculated = reconstruction_score(
            nodes,
            base,
            mask
        )

        if not math.isclose(
            calculated,
            expected,
            abs_tol=TOL,
            rel_tol=0.0
        ):

            raise ArithmeticError(
                "Stablo uvodi strukturnu pristrasnost."
            )

    verify_tree_normalization(
        nodes,
        base
    )


# ============================================================
# 27. NEZAVISNA ISCRPNA PROVERA
#
# Provera na prostoru od 12 brojeva.
#
# Sve sedmorke se izracunavaju direktno preko
# proizvoda empirijskih odnosa.
#
# Rezultat se poredi sa hijerarhijskom raspodelom.
# ============================================================

def verify_exact_decoder():

    width = 12

    nodes = build_tree(
        width
    )

    odds = np.asarray(
        [
            0.17,
            0.29,
            0.33,
            0.19,
            0.41,
            0.24,
            0.37,
            0.31,
            0.22,
            0.35,
            0.28,
            0.39,
        ],
        dtype=np.float64
    )

    base = combinatorial_base(
        nodes,
        odds
    )

    all_scores = {}

    denominator = 0.0

    for indices in combinations(
        range(width),
        K
    ):

        mask = sum(
            1 << index
            for index in indices
        )

        raw = math.prod(
            float(odds[index])
            for index in indices
        )

        all_scores[mask] = raw

        denominator += raw

    total_probability = 0.0

    for mask, raw in all_scores.items():

        expected = (
            raw / denominator
        )

        calculated = math.exp(
            reconstruction_score(
                nodes,
                base,
                mask
            )
        )

        if not math.isclose(
            expected,
            calculated,
            abs_tol=1.0e-12,
            rel_tol=1.0e-10
        ):

            raise ArithmeticError(
                "Kombinatorna mera nije ispravna."
            )

        total_probability += calculated

    if not math.isclose(
        total_probability,
        1.0,
        abs_tol=TOL,
        rel_tol=0.0
    ):

        raise ArithmeticError(
            "Iscrpna normalizacija nije prosla."
        )

    for max_run in (
        2,
        3,
        4,
        7
    ):

        allowed = {
            mask: math.log(
                raw / denominator
            )
            for mask, raw in all_scores.items()
            if longest_run(
                mask_to_numbers(mask)
            ) <= max_run
        }

        if not allowed:
            continue

        expected_score = max(
            allowed.values()
        )

        mask, score = exact_tree_map(
            nodes,
            base,
            selected=K,
            max_run=max_run
        )

        if mask not in allowed:

            raise ArithmeticError(
                "MAP je izabrao nedozvoljen rezultat."
            )

        if not math.isclose(
            score,
            expected_score,
            abs_tol=TOL,
            rel_tol=0.0
        ):

            raise ArithmeticError(
                "MAP maksimum nije ispravan."
            )

        if not math.isclose(
            allowed[mask],
            score,
            abs_tol=TOL,
            rel_tol=0.0
        ):

            raise ArithmeticError(
                "MAP rekonstrukcija nije ispravna."
            )


# ============================================================
# 28. PROVERA QISKIT KOREKCIJE
#
# Pri nultim parametrima:
#
# P(ancilla=1) = 1/2
#
# Pri aktivnim parametrima kvantni odziv mora
# zavisiti od vrednosti momentnih karakteristika.
# ============================================================

def verify_quantum_correction():

    zero = np.zeros(
        6,
        dtype=np.float64
    )

    active = np.asarray(
        [
            0.33,
            0.12,
            0.29,
            -0.18,
            0.21,
            0.27,
        ],
        dtype=np.float64
    )

    for context in range(3):

        neutral_circuit = build_quantum_circuit(
            zero,
            context
        )

        active_circuit = build_quantum_circuit(
            active,
            context
        )

        operator = np.asarray(
            Operator(active_circuit).data
        )

        if not np.allclose(
            operator.conj().T @ operator,
            np.eye(8),
            atol=TOL,
            rtol=0.0
        ):

            raise ArithmeticError(
                "Kvantni operator nije unitaran."
            )

        accepted = []

        for index in range(4):

            initial = np.zeros(
                8,
                dtype=np.complex128
            )

            initial[index] = 1.0

            neutral_state = Statevector(
                initial
            ).evolve(
                neutral_circuit
            )

            neutral_probability = float(
                np.sum(
                    np.abs(
                        neutral_state.data[4:]
                    ) ** 2
                )
            )

            if not math.isclose(
                neutral_probability,
                0.5,
                abs_tol=TOL,
                rel_tol=0.0
            ):

                raise ArithmeticError(
                    "Nulti kvantni uglovi nisu neutralni."
                )

            active_state = Statevector(
                initial
            ).evolve(
                active_circuit
            )

            active_probability = float(
                np.sum(
                    np.abs(
                        active_state.data[4:]
                    ) ** 2
                )
            )

            accepted.append(
                active_probability
            )

        if max(accepted) - min(accepted) <= TOL:

            raise ArithmeticError(
                "Kvantna korekcija nije aktivna."
            )


# ============================================================
# 29. ZAVRSNO UCENJE NA CELOJ ISTORIJI
# ============================================================

def final_next(
    states,
    parameters
):

    model = fit_model(
        states,
        parameters
    )

    prepared = model.prepared

    latest_counts = node_counts(
        states[-1:],
        prepared.nodes
    )

    instruments = temporal_instruments(
        latest_counts,
        prepared.branches
    )[0]

    distribution = direct_quantum_next(
        model,
        instruments
    )

    verify_tree_normalization(
        prepared.nodes,
        distribution,
        selected=K
    )

    mask, score = exact_tree_map(
        prepared.nodes,
        distribution,
        selected=K,
        max_run=MAX_RUN
    )

    prediction = mask_to_numbers(
        mask
    )

    validate_prediction(
        prediction
    )

    reconstructed = reconstruction_score(
        prepared.nodes,
        distribution,
        mask
    )

    if not math.isclose(
        reconstructed,
        score,
        abs_tol=TOL,
        rel_tol=0.0
    ):

        raise ArithmeticError(
            "NEXT verovatnoca nije ispravno rekonstruisana."
        )

    if not math.isfinite(score):

        raise ArithmeticError(
            "NEXT nema konacnu log-verovatnocu."
        )

    if score > TOL:

        raise ArithmeticError(
            "NEXT verovatnoca prelazi 1."
        )

    # Provera stvarnog kvantnog doprinosa.

    quantum_change = float(
        np.max(
            np.abs(
                distribution
                -
                prepared.base
            )
        )
    )

    if quantum_change <= 1.0e-10:

        print()
        print(
            "Upozorenje: kvantna korekcija je numericki zanemarljiva."
        )

    # Dijagnostika prethodnog degenerisanog rezultata.
    # Kombinacija se ne zabranjuje vestacki.

    previous_problem = (
        1, 2, 3, 4, 6, 7, 8
    )

    if prediction == previous_problem:

        print()
        print(
            "Upozorenje: ponovljen je problematicni maksimum V1."
        )

    if DETAILS:

        base_score = reconstruction_score(
            prepared.nodes,
            prepared.base,
            mask
        )

        print()
        print("Zavrsna GMM V2 dijagnostika")

        print(
            f"Istorijski prelazi: {len(states) - 1}"
        )

        print(
            f"Pooling: {parameters.pooling:.2f}"
        )

        print(
            f"HAC pomaci: {parameters.hac_lags}"
        )

        print(
            f"Prvi kriterijum: "
            f"{model.first_objective:.12e}"
        )

        print(
            f"Drugi kriterijum: "
            f"{model.second_objective:.12e}"
        )

        print(
            f"Konvergencija: {model.converged}"
        )

        for index, angle in enumerate(
            model.angles,
            start=1
        ):

            print(
                f"Theta {index}: {angle:.10f}"
            )

        print(
            f"Maksimalna Quantum promena: "
            f"{quantum_change:.12e}"
        )

        print(
            f"Osnovni log P: {base_score:.10f}"
        )

        print(
            f"Quantum log P: {score:.10f}"
        )

        print(
            f"Quantum promena log P: "
            f"{score - base_score:.10f}"
        )

        print(
            f"NEXT P: {math.exp(score):.12e}"
        )

        print(
            f"Najduzi uzastopni niz: "
            f"{longest_run(prediction)}"
        )

    return (
        prediction,
        score,
        model.angles.copy(),
        distribution,
        model.converged
    )


# ============================================================
# 30. OBRADA JEDNOG CSV-a
# ============================================================

def process_file(path):

    draws = load_csv(
        path
    )

    states = encode_draws(
        draws
    )

    train_end, validation_end = (
        chronological_split(
            len(states)
        )
    )

    (
        parameters,
        validation_nll,
        validation_success
    ) = select_parameters(
        states,
        train_end,
        validation_end
    )

    (
        test_nll,
        test_success
    ) = evaluate_test(
        states,
        validation_end,
        parameters
    )

    (
        prediction,
        log_probability,
        angles,
        distribution,
        final_success
    ) = final_next(
        states,
        parameters
    )

    converged = bool(
        validation_success
        and test_success
        and final_success
    )

    if DETAILS:

        print()
        print(f"CSV: {path.name}")

        print(
            f"Ukupno kola: {len(states)}"
        )

        print(
            f"Trening: {train_end}"
        )

        print(
            f"Validacija: "
            f"{validation_end - train_end}"
        )

        print(
            f"Test: "
            f"{len(states) - validation_end}"
        )

    return Result(
        filename=path.name,
        validation_nll=validation_nll,
        test_nll=test_nll,
        prediction=prediction,
        log_probability=log_probability,
        angles=angles,
        distribution=distribution,
        converged=converged
    )


# ============================================================
# 31. PROVERA ISTIH NEXT KOMBINACIJA
# ============================================================

def check_duplicate_predictions(results):

    for first, second in combinations(
        results,
        2
    ):

        if first.prediction != second.prediction:
            continue

        angle_difference = float(
            np.max(
                np.abs(
                    first.angles
                    -
                    second.angles
                )
            )
        )

        distribution_difference = float(
            np.max(
                np.abs(
                    first.distribution
                    -
                    second.distribution
                )
            )
        )

        print()
        print("PROVERA ISTOG NEXT REZULTATA")
        print(first.filename)
        print(second.filename)

        print(
            f"Razlika raspodela: "
            f"{distribution_difference:.8e}"
        )

        print(
            f"Razlika uglova: "
            f"{angle_difference:.8e}"
        )

        if (
            distribution_difference <= TOL
            and angle_difference <= TOL
        ):

            print(
                "Upozorenje: moguca degeneracija modela."
            )

        else:

            print(
                "Isti maksimum zahteva proveru prediktivnog doprinosa."
            )


# ============================================================
# 32. KRATAK ISPIS
# ============================================================

def print_result(result):

    formatted = " ".join(
        f"{number:02d}"
        for number in result.prediction
    )

    print()
    print(result.filename)

    print(
        f"VALIDACIJA | NLL "
        f"{result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL "
        f"{result.test_nll:.8f}"
    )

    print(
        f"NEXT       | {formatted}"
    )

    if not result.converged:

        print(
            "UPOZORENJE | GMM nije potvrdio punu konvergenciju."
        )


# ============================================================
# 33. MAIN
# ============================================================

def main():

    print("=" * 66)
    print("Quantum Pearson Hansen GMM V1")
    print("Combinatorial Measure | Two-Step GMM | HAC")
    print("Qiskit Ancilla Correction | Exact Tree MAP")
    print("=" * 66)

    verify_tree_neutrality()

    verify_exact_decoder()

    verify_quantum_correction()

    if DETAILS:

        print("Neutralnost stabla: OK")
        print("Kombinatorna normalizacija: OK")
        print("Egzaktni MAP maksimum: OK")
        print("Qiskit korekcija: OK")

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        results.append(
            result
        )

        print_result(
            result
        )

    check_duplicate_predictions(
        results
    )

    print()
    print("=" * 66)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Pearson Hansen GMM V1
Combinatorial Measure | Two-Step GMM | HAC
Qiskit Ancilla Correction | Exact Tree MAP
==================================================================

loto7_4736_k99.csv
VALIDACIJA | NLL 16.54718267
TEST       | NLL 16.54786312
NEXT       | 08 10 22 23 26 29 34

loto7_4736_k99_loto_2990.csv
VALIDACIJA | NLL 16.56186143
TEST       | NLL 16.55012888
NEXT       | 03 06 07 08 09 35 39

loto7_4736_k99_loto_plus_1746.csv
VALIDACIJA | NLL 16.57757017
TEST       | NLL 16.55644474
NEXT       | 02 08 11 18 23 26 29
UPOZORENJE | GMM nije potvrdio punu konvergenciju.

==================================================================
"""



"""
1. Karl Pearson — Method of Moments
Koristim princip učenja raspodele usklađivanjem teorijskih i empirijskih momenata.
2. Lars Peter Hansen — Generalized Method of Moments (GMM)
Proširujem učenje na više istovremenih uslova koji opisuju zavisnosti između prethodnih i narednih kola.

- Učim uslovne momente istorijskih prelaza.
- Qiskit parametrizovanim kvantnim kolom formira prediktivnu raspodelu.
- GMM optimizuje parametre kvantnog kola smanjivanjem odstupanja između naučenih i kvantnih momenata.
- NEXT određujem iz optimizovanih amplituda.

Posebnost metode je učenje kvantne raspodele preko sistema momentnih uslova, bez unapred zadate porodice raspodele.

GMM podešava kvantno kolo čije amplitude određuju raspodelu sedmorki. 


V1 objedinjuje Pearsonovu metodu momenata i Hansenov dvostepeni GMM.
- Pearson — učenje prvog i drugog uslovnog momenta iz istorijskih prelaza.
- Hansen  — optimizacija preko više momentnih uslova, uz procenu njihove kovarijanse.
- Quantum — parametrizovano Qiskit kolo sa kontrolisanim rotacijama i spregnutim qubitima.
- Dekoder — hijerarhijska raspodela sedam brojeva kroz binarno stablo sa egzaktnim izborom maksimuma.
Model koristi najviše tri qubita po lokalnoj kvantnoj raspodeli. Cela sedmorka nastaje povezivanjem tih raspodela.


Quantum deo — svih šest uglova kvantnog kola uči se minimizacijom momentnih odstupanja. Qiskit učestvuje u obe faze GMM optimizacije, validaciji, testu i direktnom formiranju NEXT raspodele.

Klasični deo — priprema empirijskih momenata, HAC kovarijansa, numerička optimizacija i egzaktni hijerarhijski dekoder.

Matematički sam pregledao momentne uslove, normalizaciju stabla i izbor maksimuma. Ugrađene su nezavisne provere tih konstrukcija. GMM optimizacija je numerička i ne garantuje globalni minimum.

Kombinatorno ispravna osnovna raspodela preko elementarnih simetričnih polinoma i kvantnu korekciju preko pomoćnog qubita. Provera neutralnosti stabla.
Matematička neutralnost osnovne raspodele u odnosu na strukturu stabla. 
"""
