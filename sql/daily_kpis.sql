-- Daily e-commerce KPIs from the Olist tables.
-- Parameters: :start_date, :end_date (YYYY-MM-DD, inclusive)
WITH order_revenue AS (
    SELECT order_id,
           SUM(price)         AS item_revenue,
           SUM(freight_value) AS freight
    FROM order_items
    GROUP BY order_id
),
first_purchase AS (
    -- customer_unique_id is the real person; customer_id changes per order
    SELECT c.customer_unique_id,
           MIN(o.order_purchase_timestamp) AS first_ts
    FROM orders o
    JOIN customers c ON c.customer_id = o.customer_id
    GROUP BY c.customer_unique_id
),
order_review AS (
    SELECT order_id, AVG(review_score) AS review_score
    FROM reviews
    GROUP BY order_id
)
SELECT
    DATE(o.order_purchase_timestamp)                                        AS day,
    COUNT(*)                                                                AS orders,
    SUM(o.order_status IN ('canceled', 'unavailable'))                      AS canceled_orders,
    ROUND(SUM(CASE WHEN o.order_status NOT IN ('canceled', 'unavailable')
                   THEN r.item_revenue END), 2)                             AS revenue,
    ROUND(SUM(CASE WHEN o.order_status NOT IN ('canceled', 'unavailable')
                   THEN r.freight END), 2)                                  AS freight,
    COUNT(DISTINCT CASE WHEN o.order_purchase_timestamp = f.first_ts
                        THEN c.customer_unique_id END)                      AS new_customers,
    ROUND(AVG(rv.review_score), 3)                                          AS avg_review_score,
    SUM(o.order_delivered_customer_date IS NOT NULL)                        AS delivered_orders,
    SUM(o.order_delivered_customer_date > o.order_estimated_delivery_date)  AS late_deliveries,
    ROUND(AVG(JULIANDAY(o.order_delivered_customer_date)
              - JULIANDAY(o.order_purchase_timestamp)), 2)                  AS avg_delivery_days
FROM orders o
LEFT JOIN order_revenue  r  ON r.order_id = o.order_id
LEFT JOIN customers      c  ON c.customer_id = o.customer_id
LEFT JOIN first_purchase f  ON f.customer_unique_id = c.customer_unique_id
LEFT JOIN order_review   rv ON rv.order_id = o.order_id
WHERE DATE(o.order_purchase_timestamp) BETWEEN :start_date AND :end_date
GROUP BY day
ORDER BY day;
