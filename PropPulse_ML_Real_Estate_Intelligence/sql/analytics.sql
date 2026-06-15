-- 1. Market trend summary
SELECT city, area, property_type,
       COUNT(*) AS listings,
       ROUND(AVG(price_aed), 0) AS avg_price_aed,
       ROUND(AVG(price_per_sqft), 1) AS avg_price_per_sqft,
       ROUND(AVG(inquiries_30d), 1) AS avg_inquiries_30d
FROM listings
GROUP BY city, area, property_type
HAVING COUNT(*) >= 50
ORDER BY city, avg_price_per_sqft DESC;

-- 2. Listings needing quality review
SELECT listing_id, city, area, property_type, quality_score,
       verified, image_count, description_length, days_online
FROM listings
WHERE high_quality = 0 OR anomaly_flag = 1
ORDER BY anomaly_flag DESC, quality_score ASC
LIMIT 500;

-- 3. Seller performance
SELECT seller_type, verified,
       COUNT(*) AS listings,
       ROUND(AVG(quality_score), 3) AS avg_quality_score,
       ROUND(AVG(inquiries_30d), 1) AS avg_inquiries,
       ROUND(AVG(days_online), 1) AS avg_days_online
FROM listings
GROUP BY seller_type, verified
ORDER BY seller_type, verified;

-- 4. Price anomaly rate by market
SELECT city, area,
       COUNT(*) AS listings,
       SUM(anomaly_flag) AS anomaly_flags,
       ROUND(100.0 * SUM(anomaly_flag) / COUNT(*), 2) AS anomaly_rate_pct
FROM listings
GROUP BY city, area
ORDER BY anomaly_rate_pct DESC;
