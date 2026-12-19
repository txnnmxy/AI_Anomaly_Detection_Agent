-- Daily revenue by product category (English names), used to drill into anomalies.
-- Parameters: :start_date, :end_date
SELECT
    DATE(o.order_purchase_timestamp)                                        AS day,
    COALESCE(t.product_category_name_english, p.product_category_name, 'unknown') AS category,
    COUNT(DISTINCT o.order_id)                                              AS orders,
    ROUND(SUM(oi.price), 2)                                                 AS revenue
FROM orders o
JOIN order_items oi ON oi.order_id = o.order_id
LEFT JOIN products p ON p.product_id = oi.product_id
LEFT JOIN category_translation t ON t.product_category_name = p.product_category_name
WHERE o.order_status NOT IN ('canceled', 'unavailable')
  AND DATE(o.order_purchase_timestamp) BETWEEN :start_date AND :end_date
GROUP BY day, category
ORDER BY day, revenue DESC;
