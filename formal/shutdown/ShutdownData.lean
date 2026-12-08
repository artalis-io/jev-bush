import Std
namespace JevBushShutdown
def coreDomain : List Nat := [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
def core : List (Nat × Nat × Nat) := [(0, 1, 1), (1, 0, 0), (2, 0, 0), (3, 0, 0), (4, 0, 0), (5, 0, 0), (6, 0, 0), (7, 0, 0), (8, 0, 0), (9, 0, 0), (10, 0, 0), (11, 0, 0), (12, 0, 0), (13, 0, 0), (14, 0, 0), (15, 0, 0)]
def httpDomain : List Nat := [0, 1, 2, 3]
def http : List (Nat × Nat × Nat) := [(0, 1, 1), (1, 0, 0), (2, 0, 0), (3, 0, 0)]
def unbindDomain : List Nat := [0, 1, 2, 3]
def unbind : List (Nat × Nat) := [(0, 1), (1, 0), (2, 0), (3, 0)]
def admissionDomain : List Nat := [0, 1, 2, 3]
def admission : List (Nat × Nat) := [(0, 0), (1, 1), (2, 0), (3, 0)]
end JevBushShutdown
