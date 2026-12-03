class BankAccount:
    def __init__(self, owner, balance=0):
        self.owner = owner
        self.balance = balance

    def deposit(self, amount):
        self.balance += amount
        return f"Deposited {amount}. New balance: {self.balance}"

    def withdraw(self, amount):
        if amount > self.balance:
            return "Insufficient funds"
        self.balance -= amount
        return f"Withdrew {amount}. New balance: {self.balance}"

account = BankAccount("Arslan", 1000)
print(account.deposit(500))    # Deposited 500. New balance: 1500
print(account.withdraw(200))   # Withdrew 200. New balance: 1300
print(account.withdraw(5000))  # Insufficient fundss