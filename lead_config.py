
LEAD_NAMES = [
    "I", "II", "III",
    "AVR", "AVL", "AVF",
    "V1", "V2", "V3",
    "V4", "V5", "V6"
]

LEAD_SUBSETS = {
    12: list(range(12)),

    6: [0, 1, 5, 6, 7, 10],

    3: [1, 7, 10],

    2: [1, 7],

    1: [1]
}


def select_leads(X, n_leads):

    if n_leads not in LEAD_SUBSETS:
        raise ValueError("Unsupported lead count")

    indices = LEAD_SUBSETS[n_leads]

    return X[:, :, indices]


if __name__ == "__main__":

    for count, indices in LEAD_SUBSETS.items():

        names = [
            LEAD_NAMES[i]
            for i in indices
        ]

        print(f"{count} leads: {names}")
