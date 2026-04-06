import numpy as np
import streamlit as st


REFERENCE_BUS = 0  # By convention, bus "0" is the reference (ground) bus.


def _inject_custom_css() -> None:
    """Add lightweight custom styling to make the UI cleaner and more attractive."""
    st.markdown(
        """
        <style>
            /* App background (soft, light) */
            .main {
                background: radial-gradient(1200px 600px at 10% 0%, #f0f9ff 0%, transparent 60%),
                            radial-gradient(900px 500px at 90% 10%, #fdf2f8 0%, transparent 55%),
                            linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
            }

            /* Slightly improve default font rendering */
            html, body, [class*="css"]  {
                -webkit-font-smoothing: antialiased;
                -moz-osx-font-smoothing: grayscale;
            }

            /* Make Streamlit header area cleaner */
            header[data-testid="stHeader"] {
                background: rgba(255,255,255,0.65);
                backdrop-filter: blur(10px);
                border-bottom: 1px solid rgba(148, 163, 184, 0.25);
            }

            /* Primary button styling */
            div.stButton > button[kind="primary"] {
                background: linear-gradient(135deg, #60a5fa, #a78bfa);
                border: 0 !important;
                border-radius: 12px !important;
                padding: 0.55rem 1.05rem !important;
                box-shadow: 0 10px 22px rgba(99, 102, 241, 0.18);
            }
            div.stButton > button[kind="primary"]:hover {
                filter: brightness(1.02);
                box-shadow: 0 12px 26px rgba(99, 102, 241, 0.22);
            }

            /* Inputs: soften borders */
            div[data-baseweb="input"] > div,
            div[data-baseweb="select"] > div {
                border-radius: 12px;
            }

            .hero-card {
                padding: 1.2rem 1.4rem;
                border-radius: 18px;
                background: rgba(255, 255, 255, 0.78);
                border: 1px solid rgba(148, 163, 184, 0.25);
                color: #0f172a;
                box-shadow: 0 16px 40px rgba(15, 23, 42, 0.08);
                margin-bottom: 0.8rem;
            }
            .hero-sub {
                opacity: 0.9;
                margin-top: 0.35rem;
                font-size: 0.95rem;
            }
            .mini-card {
                border: 1px solid rgba(148, 163, 184, 0.25);
                border-radius: 14px;
                background: #ffffff;
                padding: 0.8rem 0.9rem;
                margin-bottom: 0.45rem;
                box-shadow: 0 10px 26px rgba(15, 23, 42, 0.06);
                color: #0f172a !important;
            }
            .mini-card * {
                color: #0f172a !important;
            }
            .step-label {
                display: inline-block;
                padding: 0.2rem 0.55rem;
                border-radius: 999px;
                font-size: 0.75rem;
                font-weight: 600;
                background: linear-gradient(135deg, #dbeafe, #fae8ff);
                color: #334155;
                margin-bottom: 0.35rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _format_complex(z: complex) -> str:
    """
    Beginner-friendly complex formatting for UI display.
    Example: 0.1 + j0.2
    """
    a = float(np.real(z))
    b = float(np.imag(z))
    sign = "+" if b >= 0 else "-"
    return f"{a:.6g} {sign} j{abs(b):.6g}"


def _matrix_to_strings(Z: np.ndarray) -> list[list[str]]:
    """Convert a complex numpy matrix to a string table (for Streamlit display)."""
    return [[_format_complex(Z[r, c]) for c in range(Z.shape[1])] for r in range(Z.shape[0])]


def build_zbus(num_buses: int, elements: list[dict]) -> tuple[np.ndarray, list[dict]]:
    """
    Build the bus impedance matrix (Zbus) using the classic Zbus building algorithm.

    We assume buses are numbered 1..num_buses, and bus 0 is the reference.

    Each element is a dictionary:
      {
        "from": int (i),
        "to": int (j),
        "z": complex impedance
      }

    Returns:
      - Zbus (numpy complex matrix) sized num_buses x num_buses
      - steps (list of dictionaries) showing step-by-step formation
    """
    if num_buses <= 0:
        raise ValueError("Number of buses must be at least 1.")

    # Z will be built for non-reference buses only.
    # bus_to_index maps actual bus number -> matrix index (0..k-1)
    bus_to_index: dict[int, int] = {}
    Z = np.zeros((0, 0), dtype=np.complex128)

    steps: list[dict] = []

    def add_new_bus(bus: int) -> int:
        """Expand Z by 1 row/col for a newly introduced bus. Returns its new index."""
        nonlocal Z
        if bus in bus_to_index:
            return bus_to_index[bus]
        new_index = Z.shape[0]
        Z = np.pad(Z, ((0, 1), (0, 1)), mode="constant", constant_values=0)
        bus_to_index[bus] = new_index
        return new_index

    def snapshot(step_title: str, case_name: str, explanation: str) -> None:
        """Store a human-readable snapshot of the current Z matrix."""
        steps.append(
            {
                "title": step_title,
                "case": case_name,
                "explanation": explanation,
                "bus_order": sorted(bus_to_index.items(), key=lambda x: x[1]),  # [(bus, idx), ...]
                "Z": Z.copy(),
            }
        )

    for idx, e in enumerate(elements, start=1):
        i = int(e["from"])
        j = int(e["to"])
        z = complex(e["z"])

        # Basic input validations
        if i == j:
            raise ValueError(f"Element {idx}: 'from' bus and 'to' bus cannot be the same (bus {i}).")
        if i < 0 or j < 0 or i > num_buses or j > num_buses:
            raise ValueError(
                f"Element {idx}: bus numbers must be between 0 and {num_buses}. Got i={i}, j={j}."
            )
        if not np.isfinite(np.real(z)) or not np.isfinite(np.imag(z)):
            raise ValueError(f"Element {idx}: impedance must be finite. Got z={z!r}.")

        i_is_ref = i == REFERENCE_BUS
        j_is_ref = j == REFERENCE_BUS

        i_exists = i in bus_to_index
        j_exists = j in bus_to_index

        # -------------------------
        # Case selection
        # -------------------------
        if i_is_ref or j_is_ref:
            # One end is reference; the other is a non-reference bus.
            other_bus = j if i_is_ref else i
            other_exists = other_bus in bus_to_index

            if not other_exists:
                # Case 1: New bus connected to reference
                p = add_new_bus(other_bus)
                Z[p, p] = z
                snapshot(
                    step_title=f"Step {idx}: Element ({i} - {j}), z={_format_complex(z)}",
                    case_name="Case 1: New bus connected to reference",
                    explanation=(
                        f"Bus {other_bus} is new and is connected to the reference bus.\n"
                        f"Z[{other_bus},{other_bus}] is set to the branch impedance."
                    ),
                )
            else:
                # Case 3: Link between existing bus and reference
                k = bus_to_index[other_bus]
                denom = Z[k, k] + z
                if denom == 0:
                    raise ZeroDivisionError(
                        f"Element {idx} (Case 3): division by zero because (Zkk + z) = 0 for bus {other_bus}."
                    )
                Z = Z - (np.outer(Z[:, k], Z[k, :]) / denom)
                snapshot(
                    step_title=f"Step {idx}: Element ({i} - {j}), z={_format_complex(z)}",
                    case_name="Case 3: Link between existing bus and reference",
                    explanation=(
                        f"Bus {other_bus} already exists and is linked to reference.\n"
                        "Update formula:\n"
                        "  Znew = Zold - (Zcol_k * Zrow_k) / (Zkk + z)"
                    ),
                )

        else:
            # Neither end is reference => connection between two non-reference buses.
            if i_exists and (not j_exists):
                # Case 2: New bus connected to existing bus
                existing_bus, new_bus = i, j
                q = bus_to_index[existing_bus]
                p = add_new_bus(new_bus)

                # Copy column/row of the existing bus into the new bus
                Z[:-1, p] = Z[:-1, q]
                Z[p, :-1] = Z[q, :-1]
                Z[p, p] = Z[q, q] + z

                snapshot(
                    step_title=f"Step {idx}: Element ({i} - {j}), z={_format_complex(z)}",
                    case_name="Case 2: New bus connected to existing bus",
                    explanation=(
                        f"Bus {new_bus} is new and connected to existing bus {existing_bus}.\n"
                        "Update rules:\n"
                        "  Z(:,p) = Z(:,q),  Z(p,:) = Z(q,:)\n"
                        "  Zpp = Zqq + z"
                    ),
                )

            elif j_exists and (not i_exists):
                # Case 2 (swapped): New bus connected to existing bus
                existing_bus, new_bus = j, i
                q = bus_to_index[existing_bus]
                p = add_new_bus(new_bus)

                Z[:-1, p] = Z[:-1, q]
                Z[p, :-1] = Z[q, :-1]
                Z[p, p] = Z[q, q] + z

                snapshot(
                    step_title=f"Step {idx}: Element ({i} - {j}), z={_format_complex(z)}",
                    case_name="Case 2: New bus connected to existing bus",
                    explanation=(
                        f"Bus {new_bus} is new and connected to existing bus {existing_bus}.\n"
                        "Update rules:\n"
                        "  Z(:,p) = Z(:,q),  Z(p,:) = Z(q,:)\n"
                        "  Zpp = Zqq + z"
                    ),
                )

            elif i_exists and j_exists:
                # Case 4: Link between two existing buses
                k = bus_to_index[i]
                l = bus_to_index[j]
                denom = Z[k, k] + Z[l, l] - 2 * Z[k, l] + z
                if denom == 0:
                    raise ZeroDivisionError(
                        f"Element {idx} (Case 4): division by zero because denominator = 0 for link {i}-{j}."
                    )
                diff_col = Z[:, k] - Z[:, l]
                diff_row = Z[k, :] - Z[l, :]
                Z = Z - (np.outer(diff_col, diff_row) / denom)
                snapshot(
                    step_title=f"Step {idx}: Element ({i} - {j}), z={_format_complex(z)}",
                    case_name="Case 4: Link between two existing buses",
                    explanation=(
                        f"Both buses {i} and {j} already exist.\n"
                        "Update formula:\n"
                        "  Znew = Zold - ((Z(:,k)-Z(:,l))*(Z(k,:)-Z(l,:))) / (Zkk+Zll-2Zkl+z)"
                    ),
                )

            else:
                # Neither bus exists yet -> Zbus building algorithm cannot apply this element first.
                raise ValueError(
                    f"Element {idx}: buses {i} and {j} are both new. "
                    "Zbus building needs at least one existing bus (or reference) first. "
                    "Try reordering your elements so a bus is introduced before it is used."
                )

    # Convert internal Z (only for encountered buses) into a full num_buses x num_buses matrix.
    Z_full = np.zeros((num_buses, num_buses), dtype=np.complex128)
    for bus_a, idx_a in bus_to_index.items():
        for bus_b, idx_b in bus_to_index.items():
            # bus numbers are 1..num_buses in output matrix indices 0..num_buses-1
            Z_full[bus_a - 1, bus_b - 1] = Z[idx_a, idx_b]

    return Z_full, steps


def main() -> None:
    st.set_page_config(page_title="Zbus Builder (Step-by-step)", layout="wide")
    _inject_custom_css()
    st.markdown(
        """
        <div class="hero-card">
            <div style="display:flex; align-items:center; gap:0.75rem;">
                <div style="
                    width:44px; height:44px; border-radius:14px;
                    background: linear-gradient(135deg, #60a5fa, #a78bfa);
                    box-shadow: 0 12px 24px rgba(99, 102, 241, 0.18);
                "></div>
                <div>
                    <h2 style="margin: 0; line-height: 1.2;">Zbus (Bus Impedance Matrix) Calculator</h2>
                    <div class="hero-sub">
                        Build Zbus using the Zbus building algorithm (Cases 1-4). Reference bus is <b>0</b>.
                    </div>
                </div>
            </div>
            <div class="hero-sub">
                Tip: If an element uses two *new* buses first, reorder elements so a bus is introduced before reuse.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.subheader("Inputs")
        num_buses = st.number_input("Number of buses (excluding reference bus 0)", min_value=1, step=1, value=3)
        num_elements = st.number_input("Number of elements (lines/branches)", min_value=1, step=1, value=3)
        st.divider()
        st.markdown(
            "- **Bus numbering**: Use buses 1..N, and **0 for reference**.\n"
            "- **Impedance**: Enter R and X (Ohms). The app uses $z = R + jX$."
        )

    c_left, c_mid, c_right = st.columns(3)
    with c_left:
        st.markdown(
            f'<div class="mini-card"><b>Configured buses</b><br>{int(num_buses)}</div>',
            unsafe_allow_html=True,
        )
    with c_mid:
        st.markdown(
            f'<div class="mini-card"><b>Configured elements</b><br>{int(num_elements)}</div>',
            unsafe_allow_html=True,
        )
    with c_right:
        st.markdown(
            '<div class="mini-card"><b>Reference bus</b><br>Bus 0</div>',
            unsafe_allow_html=True,
        )

    st.subheader("Line / Element Data")
    st.write("Enter each element as: from bus $i$, to bus $j$, and impedance $R + jX$.")

    elements: list[dict] = []
    for k in range(int(num_elements)):
        with st.container(border=True):
            st.markdown(f"**Element {k + 1}**")
            c1, c2, c3, c4 = st.columns([1, 1, 1, 1])
            with c1:
                i = st.number_input(f"From bus i (Element {k + 1})", min_value=0, max_value=int(num_buses), step=1, value=0)
            with c2:
                j = st.number_input(f"To bus j (Element {k + 1})", min_value=0, max_value=int(num_buses), step=1, value=min(k + 1, int(num_buses)))
            with c3:
                r = st.number_input(f"R (Ohms) (Element {k + 1})", value=0.1, step=0.01, format="%.6f")
            with c4:
                x = st.number_input(f"X (Ohms) (Element {k + 1})", value=0.2, step=0.01, format="%.6f")

            elements.append({"from": int(i), "to": int(j), "z": complex(float(r), float(x))})

    compute = st.button("Compute Zbus", type="primary")

    if compute:
        try:
            Z_full, steps = build_zbus(int(num_buses), elements)

            st.success("Zbus computed successfully.")
            st.subheader("Step-by-step Zbus Formation")

            if len(steps) == 0:
                st.info("No steps to display (no elements).")
            else:
                for s in steps:
                    title = s["title"]
                    case_name = s["case"]
                    explanation = s["explanation"]
                    Z_step = s["Z"]
                    bus_order = s["bus_order"]

                    # bus_order is [(bus_number, internal_index), ...]
                    labels = [f"Bus {b}" for (b, _) in bus_order]

                    with st.expander(f"{title}  —  {case_name}", expanded=False):
                        st.markdown('<span class="step-label">Matrix Update</span>', unsafe_allow_html=True)
                        st.write(explanation)
                        if Z_step.size == 0:
                            st.info("Z is currently empty.")
                        else:
                            st.write("Current internal Z matrix (for buses introduced so far):")
                            st.dataframe(
                                _matrix_to_strings(Z_step),
                                use_container_width=True,
                                hide_index=False,
                                column_config={i: st.column_config.Column(labels[i]) for i in range(len(labels))},
                            )

            st.subheader("Final Zbus Matrix (size N × N)")
            st.write("Zbus is shown for buses 1..N (reference bus 0 is not included in the matrix).")

            final_labels = [f"Bus {b}" for b in range(1, int(num_buses) + 1)]
            st.dataframe(
                _matrix_to_strings(Z_full),
                use_container_width=True,
                hide_index=False,
                column_config={i: st.column_config.Column(final_labels[i]) for i in range(len(final_labels))},
            )

        except ZeroDivisionError as e:
            st.error("A division-by-zero occurred while building Zbus.")
            st.exception(e)
        except Exception as e:
            st.error("Invalid input or algorithm cannot proceed with the given element order.")
            st.exception(e)


if __name__ == "__main__":
    main()

