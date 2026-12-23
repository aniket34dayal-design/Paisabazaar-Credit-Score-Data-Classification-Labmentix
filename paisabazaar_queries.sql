-- Import paisabazaar_cleaned.csv as a table named credit (tested in SQLite)

-- 1. Total records and unique customers
SELECT COUNT(*) AS records, COUNT(DISTINCT Customer_ID) AS customers FROM credit;

-- 2. Duplicate check: one record per customer per month (no rows = no duplicates)
SELECT Customer_ID, Month, COUNT(*) AS copies
FROM credit
GROUP BY Customer_ID, Month
HAVING COUNT(*) > 1;

-- 3. Missing value check on key columns
SELECT SUM(CASE WHEN Annual_Income IS NULL THEN 1 ELSE 0 END) AS missing_income,
       SUM(CASE WHEN Outstanding_Debt IS NULL THEN 1 ELSE 0 END) AS missing_debt,
       SUM(CASE WHEN Credit_Score IS NULL THEN 1 ELSE 0 END) AS missing_score
FROM credit;

-- 4. Credit score distribution
SELECT Credit_Score, COUNT(*) AS records,
       ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM credit), 1) AS pct
FROM credit
GROUP BY Credit_Score
ORDER BY records DESC;

-- 5. Average debt, interest rate and delay by credit score
SELECT Credit_Score,
       ROUND(AVG(Outstanding_Debt), 2) AS avg_debt,
       ROUND(AVG(Interest_Rate), 2) AS avg_interest,
       ROUND(AVG(Delay_from_due_date), 2) AS avg_delay_days
FROM credit
GROUP BY Credit_Score;

-- 6. Share of Poor records by number of loans
SELECT Num_of_Loan, COUNT(*) AS records,
       ROUND(100.0 * AVG(CASE WHEN Credit_Score = 'Poor' THEN 1 ELSE 0 END), 1) AS poor_pct
FROM credit
GROUP BY Num_of_Loan
ORDER BY Num_of_Loan;

-- 7. Share of Poor records by minimum-amount payment
SELECT Payment_of_Min_Amount,
       ROUND(100.0 * AVG(CASE WHEN Credit_Score = 'Poor' THEN 1 ELSE 0 END), 1) AS poor_pct
FROM credit
GROUP BY Payment_of_Min_Amount;

-- 8. Top 10 customers by average outstanding debt
SELECT Customer_ID, ROUND(AVG(Outstanding_Debt), 2) AS avg_debt
FROM credit
GROUP BY Customer_ID
ORDER BY avg_debt DESC
LIMIT 10;

-- 9. Top 3 debt holders within each occupation (window function)
WITH c AS (
    SELECT Occupation, Customer_ID, MAX(Outstanding_Debt) AS debt
    FROM credit
    GROUP BY Occupation, Customer_ID
),
r AS (
    SELECT *, RANK() OVER (PARTITION BY Occupation ORDER BY debt DESC) AS rnk
    FROM c
)
SELECT * FROM r WHERE rnk <= 3 ORDER BY Occupation, rnk;
