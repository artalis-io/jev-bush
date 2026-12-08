import RingData
set_option maxRecDepth 8192
set_option maxHeartbeats 800000
namespace JevBushRing
def inputs : List (List Nat) := [2,4,8].flatMap fun c =>
  (List.range (c+2)).flatMap fun i => (List.range (c+1)).flatMap fun d =>
    [0,1].map fun s => [c,i,d,s]
def accepted (r : List Nat) : Bool := r[1]! != r[0]!+1 && r[2]! < r[0]!
def available (r : List Nat) : Bool := r[2]! > 0 || accepted r
theorem fullCoverage : domain = inputs ∧ rows.map (List.take 4) = domain := by decide
theorem admission : ∀ r ∈ rows, r[4]! = (if accepted r then 1 else 0) := by decide
theorem consumption : ∀ r ∈ rows,
  r[5]! = (if !available r then 8 else if r[3]! == 1 then 9 else 0) ∧
  r[6]! = (if available r && r[3]! == 0 then 1 else 0) ∧ r[7]! = 1 := by decide
theorem slots : ∀ r ∈ rows,
  r[8]! = (if accepted r then (if r[1]! < r[0]! then r[1]! else 18446744073709551614 % r[0]!) else r[0]!) := by decide
theorem publication : edges = 15 ∧ seen = 15 ∧ order = 3 := by decide
theorem indexBound (w c : Nat) (h : 0 < c) : w % c < c := Nat.mod_lt w h
theorem counterFence (w : Nat) (h : w < 18446744073709551615) :
  w+1 < 18446744073709551616 := by omega
#print axioms fullCoverage
#print axioms admission
#print axioms consumption
#print axioms slots
#print axioms publication
#print axioms indexBound
#print axioms counterFence
end JevBushRing
