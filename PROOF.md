# Proof of the limit 0.574850656971

## 1. The game and the starting inequality

The referee holds qubits R₁, R₂. Alice holds qubits A₁, A₂ and a private register, Bob holds B₁, B₂ and a private register.
The referee sends the same uniformly random question x = (x₁, x₂) to both. Alice applies a unitary U_x and Bob a unitary V_x.
In copy j the referee tests R_j together with A_j if x_j = 0, or with B_j if x_j = 1. The players win if both tested pairs
are in the Bell state Φ = (|00⟩ + |11⟩)/√2. The score is the average winning probability. The limit is for all private
dimensions, all shared states and all unitaries.

It is enough to treat pure states ψ, because a mixed state can be purified in Alice's private register. Let Π_x be the
winning projection at question x, pulled back through the unitaries. Put S = Σ_x |Π_x ψ|², so the score is S/4. If S = 0 there
is nothing to prove. Otherwise put g_x = Π_x ψ/√S. Then Σ_x |g_x|² = 1 and

    √S = Σ_x ⟨ψ, Π_x ψ⟩/√S = ⟨ψ, Σ_x g_x⟩ ≤ |Σ_x g_x|,   so   4 · score ≤ |Σ_x g_x|².      (1)

The rest bounds the right side.

## 2. The word rules

At question x a player *holds* copy j if the referee tests that player's qubit there. Alice holds the copies with x_j = 0 and
Bob those with x_j = 1. Let P_u be a two-copy Pauli matrix, where the mask u says which of I, X, Y, Z stands on each copy.
For a mask that touches only copies Alice holds at x, define her **letter**

    A_x(u) = conj(P_u) on R₁R₂  ⊗  U_x* P_u U_x on Alice's registers,

where conj means complex conjugation. Bob's letters B_x(u) are the same with V_x. Let ε(u, v) = −1 if P_u and P_v anticommute
and +1 otherwise. Products of letters are **words**. The *total* of a word is the mask of the product of its Paulis.

**(a) Same player, same question.** P_u P_v is a phase times P_{u+v}. The referee factor has the conjugate phase, so the phases
cancel: A_x(u) A_x(v) = A_x(u+v). Letters are Hermitian and square to 1. So neighbours of the same question can be
multiplied, and the adjoint of a word is the reversed word.

**(b) Different players.** Their own registers commute. Only the referee factors matter, so for words a and b
A(a) B(b) = ε(total a, total b) B(b) A(a).

**(c) Letters next to an accepted vector.** The Bell state satisfies (conj(P) ⊗ P) Φ = Φ. The state g_x passes the test after
the unitaries of question x. So A_x(u) g_x = g_x and B_x(u) g_x = g_x for all allowed masks u.

A **row** (x, a, b) is the vector A(a) B(b) g_x. By (a) and (b), the inner product of two rows is, up to a sign,
⟨g_x, A(a) B(b) g_y⟩ with shortened words a and b. By (c), a letter of question x next to g_x, or of question y next to g_y,
can be dropped. If it first has to pass the other player's word, (b) gives the sign.

**(d) Zeros.** Let x = y and let a be empty. For any mask u that Alice may use at x, (c) and (b) give

    ⟨g_x, B(b) g_x⟩ = ⟨A_x(u) g_x, B(b) A_x(u) g_x⟩ = ε(u, total b) ⟨g_x, B(b) g_x⟩.

So the moment is zero if some such u anticommutes with the total of b. This happens exactly when the total of b touches a
copy that Alice holds. The same holds with the players exchanged.

**(e) Symmetries.** Each of these turns a strategy into another one with the same score, and rows into rows up to a sign:

- renaming the axes X, Y, Z of one copy by any of the 6 permutations. Take a single-qubit Clifford matrix C with
  C P_i C* = ±P_π(i), and use conj(C) on R_j and C on A_j and B_j. The signs appear twice and cancel;
- exchanging the two copies, which exchanges the bits of x;
- exchanging the players, which replaces x by 3 − x. The words change places, and (b) gives the sign ε(total a, total b).

Together they form a group of 6 · 6 · 2 · 2 = 144 elements. From now on let M be the table of the numbers Re⟨v_r, v_s⟩ over all
rows, averaged over the 144 strategies. M is an average of positive semidefinite matrices, so it is positive semidefinite,
and it does not change when both rows are moved. The vector sum in (1) moves with the strategy, so its length stays the same.

**(f) Complex conjugation.** Re⟨g_x, A(a) B(b) g_y⟩ = Re⟨g_y, B(b)* A(a)* g_x⟩, which is ε(total a, total b) times the moment of
the reversed words with x and y exchanged.

By (a) to (f), every entry of M is zero or a sign times a named **moment** y_w. Moments that (e) and (f) make equal get
one name. If they give a moment both signs, it is zero.

**(g) Sizes.** Every moment satisfies |y_w| ≤ 1/2. For x ≠ y, |⟨g_x, W g_y⟩| ≤ |g_x| |g_y| ≤ (|g_x|² + |g_y|²)/2 ≤ 1/2, because
W is unitary. For x = y the average contains questions x and 3 − x equally often, so it is at most
(|g_x|² + |g_{3−x}|²)/2 ≤ 1/2. Let y₀₀ and y₀₁ be the averaged |g_x|² for x = 0 and x = 1. Then

    y₀₀, y₀₁ ≥ 0   and   2 y₀₀ + 2 y₀₁ = 1.      (2)

## 3. The certificate

We use all rows with at most three letters. They form 569 groups under the symmetries, 34,402 rows in total, and lead to
763,198 different moments.

Let ρ be an integer matrix representation of the symmetry group, of size d, that keeps a positive definite integer form C:
ρ(g)ᵀ C ρ(g) = C. For representative rows r and s and integer vectors u and w put

    L[(r,u), (s,w)] = Σ_g (uᵀ C ρ(g) w) M[r, g s],      (3)

where g s includes its sign. **L is positive semidefinite.** Put e_i(r,u) = Σ_g (ρ(g)u)_i · g v_r. Since M does not change when both
rows are moved, Σ_ij C_ij ⟨e_i(r,u), e_j(s,w)⟩ = Σ_{g,h} (uᵀ C ρ(g⁻¹h) w) M[r, g⁻¹h s] = 144 · L[(r,u), (s,w)], and C is positive.

There are 18 such representations, numbered by k. The certificate is one lower triangular matrix Z_k for each, with whole number entries
in units of 2⁻⁵⁰, and the vectors u that belong to its rows. Expanding (1) and (3) in moments gives

    |Σ_x g_x|² + Σ_k d_k ⟨Z_k Z_kᵀ, L_k⟩ = Σ_w f_w y_w      (4)

with numbers f_w that follow exactly from the certificate. The second term on the left is not negative. With (2) and (g),

    4 · score ≤ Σ_w f_w y_w ≤ max(f₀₀, f₀₁)/2 + (1/2) Σ_{other w} |f_w|.      (5)

This holds for **any** integers Z_k. The solver found integers for which all other f_w almost vanish. Exact arithmetic gives

    f₀₀ = 4.598804263137…,   f₀₁ = 4.598805255476…,   Σ_other |f_w| = 2.853 · 10⁻¹⁰,

and (5) gives **score ≤ 0.574850656971**, rounded up in the last digit.

## 4. What the checker does

[check.py](check.py) gets the certificate and trusts nothing in it. It

1. builds all rows and the 144 symmetries from six generators, and checks that the integer matrices multiply like the group and keep C;
2. applies [rules.py](rules.py) to all 19,574,738 pairs (representative, row);
3. checks on 4,000 random pairs that the moment does not change when both rows are moved;
4. computes every f_w exactly. Entries are cut into 13-bit digits, and a bound checked while it runs keeps every partial sum of the
   fast matrix products below 2⁵³, where float64 is exact for whole numbers. Forty random entries are compared with
   plain Python integers computed straight from (3);
5. adds up (5) as an exact fraction and rounds up.

## 5. What this does not show

- The exact value of the game remains open. The best known score is t/16 = 0.574815156…, where t is the largest root of
  t³ − 14t² + 47t − 26.
- This text, the word rules and the checker have not been formalized in Lean and have had no outside review.
- The number comes from words of up to three letters. Numerically, this family cannot give a limit clearly below 0.57485.
